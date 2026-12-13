#include "native_neighbors.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>
namespace py=pybind11;

void NativeNeighbors::prepare(bool check_sampling_cell, Tensor hotpp_status, bool cache_cell,
                              bool fuse_displacement) {
    bool reuse=false,checked_displacement=false,exceeded=false;
    if(cache_cell) {
        TORCH_CHECK(!check_sampling_cell && hotpp_status.defined(), "Expected unbiased HotPP native bridge");
        hotpp_status.zero_();
        const auto& last=hotpp_cell.device;
        // A hit for the last validated cell alone cannot certify the Verlet
        // reference. Compare the two owned CPU boxes first. The CUDA check
        // below also compares all nine entries of the *current* device box.
        double threshold2=0.;
        if(fuse_displacement && last.defined() && ref_r.defined() && skin>0. &&
           torch::equal(ref_box,hotpp_cell.host)) {
            const double guard=64*std::numeric_limits<double>::epsilon()*
                std::max({cutoff+skin,hotpp_cell.magnitude,1.});
            // Preserve the subtraction rounding of the stretch=1 branch.
            const double remaining=(cutoff+skin)-cutoff;
            if(remaining>guard) {
                const double threshold=(remaining-guard)/2.;
                threshold2=threshold*threshold;
            }
        }
        const bool combined=threshold2>0. && std::isfinite(threshold2);
        if(combined)
            launch("hotpp_displacement_geometry",unsigned((std::max<int64_t>(n,9)+255)/256),
                   256,0,n,r.data_ptr<double>(),h.data_ptr<double>(),last.data_ptr<double>(),
                   ref_r.data_ptr<double>(),threshold2,hotpp_status.data_ptr<int>());
        else
            hotpp_check("hotpp_cell_geometry",r.data_ptr<double>(),h.data_ptr<double>(),
                        last.defined()?last.data_ptr<double>():nullptr,hotpp_status.data_ptr<int>());
        const int flags=hotpp_status.item<int>();
        if(flags&1)throw std::invalid_argument("Geometry must be finite");
        reuse=last.defined() && !(flags&2);
        if(combined && reuse) {
            if(flags&8) {
                ++displacement_uncertain; // Original Torch reduction below.
            } else {
                checked_displacement=true;
                exceeded=(flags&4)!=0;
                ++displacement_hits;
            }
        }
    } else if(hotpp_status.defined()) {
        hotpp_status.zero_();
        hotpp_check("hotpp_geometry",r.data_ptr<double>(),h.data_ptr<double>(),
                    static_cast<double*>(nullptr),static_cast<double*>(nullptr),hotpp_status.data_ptr<int>());
        if(hotpp_status.item<int>())throw std::invalid_argument("Geometry must be finite");
    } else if(!torch::isfinite(r).all().item<bool>() || !torch::isfinite(h).all().item<bool>())
        throw std::invalid_argument("Geometry must be finite");
    Tensor box,inverse,height;
    if(reuse) {
        box=hotpp_cell.host;
        inverse=hotpp_cell.inverse;
        inv=hotpp_cell.device_inverse;
        height=hotpp_cell.height;
        ++cell_hits;
    } else {
        box=h.cpu();
        const auto det=torch::linalg_det(box).item<double>();
        if(!std::isfinite(det) || det<=0 || torch::linalg_cond(box).item<double>()>1.e12)
            throw std::invalid_argument("Cell must be finite, right-handed and well-conditioned");
        inverse=torch::linalg_inv(box);
        height=heights(inverse);
        auto contiguous_box=box.contiguous();auto hp=contiguous_box.data_ptr<double>();
        if(check_sampling_cell)for(int a=0;a<3;++a){int b=(a+1)%3,c=(a+2)%3;
            double x=hp[3*b+1]*hp[3*c+2]-hp[3*b+2]*hp[3*c+1];
            double y=hp[3*b+2]*hp[3*c]-hp[3*b]*hp[3*c+2];
            double z=hp[3*b]*hp[3*c+1]-hp[3*b+1]*hp[3*c];
            if(det/std::sqrt((x*x+y*y)+z*z)<=2*sampling)throw std::invalid_argument("Cell heights must be > 2 * neighbor_rc");
        }
        inv=inverse.contiguous().to(r.device());
        if(cache_cell) {
            // Copy from the validated CPU snapshot, not the caller's mutable h.
            hotpp_cell=CellCache{box,box.to(r.device()),inverse,inv,height,absmax(box)};
            ++cell_refreshes;
        }
    }
    // Always evaluate displacement and deformation against the build state.
    // Equal consecutive boxes do not imply unchanged positions or topology.
    bool expired=!ref_r.defined() || skin==0. || exceeded;
    if(!expired && !checked_displacement) {
        bool changed=!torch::equal(ref_box,box);
        const double magnitude=cache_cell?hotpp_cell.magnitude:absmax(box);
        double basic_guard=64*std::numeric_limits<double>::epsilon()*std::max({cutoff+skin,magnitude,1.});
        double guard=64*std::numeric_limits<double>::epsilon()*std::max({cutoff+skin,magnitude,roundoff,1.});
        if(changed && cell_policy==2)expired=true;
        else if(changed && cell_policy==0 && reference_single_image && (height>2*(cutoff+skin+guard)).all().item<bool>()) {
            double remaining=skin-corner_motion(ref_box,box);
            auto flags=ints({});flags.zero_();
            double threshold=std::max(0.,(remaining-guard)/2.);threshold*=threshold;
            launch("displacement",(n+127)/128,128,0,r.data_ptr(),ref_r.data_ptr(),ref_wind.data_ptr(),
                h.data_ptr(),ref_h.data_ptr(),threshold,n,flags.data_ptr());
            expired=remaining<=guard || flags.item<int>()!=0;
        } else {
            double stretch=1.;auto reference=ref_r;
            if(changed) {
                auto deformation=torch::linalg_solve(ref_box,box);
                stretch=torch::linalg_svdvals(deformation).min().item<double>();
                reference=torch::matmul(ref_r,deformation.contiguous().to(r.device()));
            }
            double remaining=stretch*(cutoff+skin)-cutoff;
            if(remaining<=basic_guard)expired=true;
            else {
                auto delta=r-reference;
                double threshold=(remaining-basic_guard)/2.;threshold*=threshold;
                expired=((delta*delta).sum(1)>=threshold).any().item<bool>();
            }
        }
    }
    if(expired)rebuild(box,inverse,cache_cell?height:Tensor{});
    ++refreshes;
}

void NativeNeighbors::rebuild(const Tensor& box,const Tensor& inverse,const Tensor& cached_height) {
    roundoff=std::max({absmax(r),absmax(box),cutoff+skin,1.});
    double radius=std::nextafter(cutoff+skin+64*std::numeric_limits<double>::epsilon()*roundoff,
                                std::numeric_limits<double>::infinity());
    if(!std::isfinite(radius*radius))throw std::invalid_argument("Unrepresentable neighbor radius");
    auto height=cached_height.defined()?cached_height:heights(inverse);
    reference_single_image=(height>2*radius).all().item<bool>();
    auto fractional=torch::matmul(r,inv);auto winding=longs({n,3});auto flag=ints({});flag.zero_();
    launch("wind",(3*n+255)/256,256,0,fractional.data_ptr(),int64_t(3*n),7,winding.data_ptr(),flag.data_ptr());
    if(flag.item<int>())throw std::invalid_argument("Fractional coordinates must be finite with magnitude < 2**40");
    auto wrapped=(r-torch::matmul(winding.to(torch::kFloat64),h)).contiguous();
    fractional-=winding;
    auto heights_cpu=height.contiguous();auto hp=heights_cpu.data_ptr<double>();
    int64_t budget=std::max(int64_t(1024),8*n),bins[3];
    for(int k=0;k<3;++k)bins[k]=std::max(int64_t(1),int64_t(std::min(std::floor(hp[k]/radius),double(budget))));
    while(bins[0]>budget/bins[1]/bins[2]){int k=0;for(int a=1;a<3;++a)if(bins[a]>bins[k])k=a;bins[k]=std::max(int64_t(1),bins[k]/2);}
    int reaches[3];for(int k=0;k<3;++k){double v=radius*bins[k]/hp[k];if(!std::isfinite(v)||v>=INT32_MAX/4)throw std::invalid_argument("Image stencil overflow");reaches[k]=std::max(1,int(std::ceil(v)));}
    if(int64_t(2*reaches[0]+1)*(2*reaches[1]+1)*(2*reaches[2]+1)>1000000)throw std::invalid_argument("Image stencil too large");
    auto atom_bins=ints({n,3}),ids=longs({n}),bin_counts=torch::zeros({bins[0]*bins[1]*bins[2]},r.options().dtype(torch::kInt64));
    launch("bins",(n+127)/128,128,0,fractional.data_ptr(),n,0.,0.,0.,double(bins[0]),double(bins[1]),double(bins[2]),
           bins[0],bins[1],bins[2],atom_bins.data_ptr(),ids.data_ptr(),bin_counts.data_ptr());
    auto starts=torch::cat({torch::zeros({1},r.options().dtype(torch::kInt64)),bin_counts.cumsum(0)});
    auto contents=torch::argsort(ids,true,0,false).to(torch::kInt32);
    auto counts=longs({n});auto dbins=torch::tensor({int(bins[0]),int(bins[1]),int(bins[2])},torch::kInt32).to(r.device());
    auto reach=torch::tensor({reaches[0],reaches[1],reaches[2]},torch::kInt32).to(r.device());
    auto periodic=torch::ones({3},r.options().dtype(torch::kInt32));
    Tensor saved;
    bool capture=n>=128 && n<=65536;
    if(capture)saved=ints({n*64*4});
    auto search=[&](const std::string& name,int fill) {
        if(name=="capture")launch(name,(n+127)/128,128,0,int(n),wrapped.data_ptr(),h.data_ptr(),winding.data_ptr(),atom_bins.data_ptr(),dbins.data_ptr(),reach.data_ptr(),periodic.data_ptr(),starts.data_ptr(),contents.data_ptr(),radius*radius,fill,counts.data_ptr(),rows.defined()?rows.data_ptr():nullptr,src.defined()?src.data_ptr():nullptr,dst.defined()?dst.data_ptr():nullptr,images.defined()?images.data_ptr():nullptr,saved.data_ptr());
        else launch(name,(n+127)/128,128,0,int(n),wrapped.data_ptr(),h.data_ptr(),winding.data_ptr(),atom_bins.data_ptr(),dbins.data_ptr(),reach.data_ptr(),periodic.data_ptr(),starts.data_ptr(),contents.data_ptr(),radius*radius,fill,counts.data_ptr(),rows.defined()?rows.data_ptr():nullptr,src.defined()?src.data_ptr():nullptr,dst.defined()?dst.data_ptr():nullptr,images.defined()?images.data_ptr():nullptr);
    };
    search(capture?"capture":"search",0);
    rows=torch::cat({torch::zeros({1},r.options().dtype(torch::kInt64)),counts.cumsum(0)});
    auto total=rows[-1].item<int64_t>();
    auto row_max=counts.max().item<int64_t>();
    TORCH_CHECK(row_max <= INT_MAX, "Native neighbor row exceeds int32 capacity");
    maximum=int(std::max(int64_t(1),row_max));
    src=ints({total});dst=ints({total});images=longs({total,3});
    if(total) {
        if(capture){launch("pack_capture",(n+127)/128,128,0,int(n),saved.data_ptr(),counts.data_ptr(),rows.data_ptr(),winding.data_ptr(),src.data_ptr(),dst.data_ptr(),images.data_ptr());if(maximum>64)search("overflow",1);}
        else search("search",1);
        if(maximum<=1024){int width=1;while(width<maximum)width*=2;launch("row_sort",n,width,32*width,rows.data_ptr(),dst.data_ptr(),images.data_ptr());}
        else {auto order=torch::arange(total,r.options().dtype(torch::kInt64));for(int k=2;k>=0;--k)order=order.index_select(0,torch::argsort(images.select(1,k).index_select(0,order),true,0,false));order=order.index_select(0,torch::argsort(dst.index_select(0,order),true,0,false));order=order.index_select(0,torch::argsort(src.index_select(0,order),true,0,false));src=src.index_select(0,order);dst=dst.index_select(0,order);images=images.index_select(0,order);}
    }
    ref_r=r.clone();ref_h=h.clone();ref_box=box.clone();ref_wind=winding;++builds;
}

// Keep integer image multiplicity and candidate order, including multiple
// images of a single atom. Check capacity before writing the captured inputs.
bool NativeNeighbors::stage_hotpp(Tensor i, Tensor j, Tensor offsets, double cutoff2, Tensor coordinates) {
    const auto edges=dst.numel(), limit=i.numel();
    const auto blocks=[](int64_t count){return unsigned((count+255)/256);};
    TORCH_CHECK(edges<=INT_MAX && limit<=INT_MAX, "HotPP edge range exceeds int32");
    auto prefix=longs({edges+1});
    prefix.zero_();
    if(edges)
        launch("hotpp_count",blocks(edges),256,0,edges,src.data_ptr(),dst.data_ptr(),
               images.data_ptr(),r.data_ptr(),h.data_ptr(),cutoff2,prefix.data_ptr());
    prefix=prefix.cumsum(0);
    // Each candidate contributes either 0 or 1. Re-evaluate this bound for
    // every rebuilt list, independently of the preceding physical edge count.
    const bool read_count=!coordinates.defined() || edges>limit;
    int64_t active=0;
    if(read_count) {
        active=prefix[edges].item<int64_t>();
        TORCH_CHECK(active>=0 && active<=limit, "HotPP resident edge capacity exceeded (",active," > ",limit,
                    "). Restore a complete checkpoint and prepare with a larger resident_edge_capacity.");
    }
    if(coordinates.defined()) {
        launch("hotpp_native_pack",blocks(std::max({edges,limit,n})),256,0,edges,limit,n,
               src.data_ptr(),dst.data_ptr(),images.data_ptr(),h.data_ptr(),prefix.data_ptr(),
               i.data_ptr<int64_t>(),j.data_ptr<int64_t>(),offsets.data_ptr<float>(),
               float(std::sqrt(cutoff2)+1.0),r.data_ptr<double>(),coordinates.data_ptr<float>());
    } else {
        launch("hotpp_pack",blocks(std::max(edges,limit)),256,0,edges,limit,active,n,
               src.data_ptr(),dst.data_ptr(),images.data_ptr(),h.data_ptr(),prefix.data_ptr(),
               i.data_ptr<int64_t>(),j.data_ptr<int64_t>(),offsets.data_ptr<float>(),
               float(std::sqrt(cutoff2)+1.0));
    }
    return read_count;
}

void NativeNeighbors::select() {
    if(!rows.defined())throw std::runtime_error("Prepare neighbors before selecting pairs");
    int64_t edges=dst.numel();auto selected=ints({(edges+31)/32+n});auto buffer=torch::zeros({n+2},r.options().dtype(torch::kInt64));
    auto output_rows=buffer.slice(0,0,n+1);
    launch("select",(n*32+127)/128,128,0,int(n),edges,rows.data_ptr(),src.data_ptr(),dst.data_ptr(),images.data_ptr(),r.data_ptr(),h.data_ptr(),inv.data_ptr(),sampling*sampling,capacity,selected.data_ptr(),output_rows.data_ptr(),buffer.data_ptr());
    output_rows.copy_(output_rows.cumsum(0));
    if(buffer[n+1].item<int64_t>())throw std::invalid_argument("Neighbor images, duplicates or capacity violate the minimum-image contract");
    launch("pack",(n*32+127)/128,128,0,int(n),rows.data_ptr(),output_rows.data_ptr(),dst.data_ptr(),selected.data_ptr(),pairs_.data_ptr());
    count_.copy_(output_rows[n]);
    launch("pad",(n*capacity+255)/256,256,0,pairs_.data_ptr(),mask_.data_ptr(),count_.data_ptr(),n*capacity,n);
}

void bind_native_neighbors(py::module_& m) {
    py::class_<NativeNeighbors,std::shared_ptr<NativeNeighbors>>(m,"NativeNeighbors")
        .def(py::init<torch::Tensor,torch::Tensor,double,double,double,int64_t,std::map<std::string,uintptr_t>>())
        .def("set_policy",&NativeNeighbors::set_policy)
        .def("prepare",[](NativeNeighbors& list){ list.prepare(); },py::call_guard<py::gil_scoped_release>())
        .def("select",&NativeNeighbors::select,py::call_guard<py::gil_scoped_release>())
        .def("candidates",&NativeNeighbors::candidates).def("packet",&NativeNeighbors::packet)
        .def_property_readonly("rebuild_count",&NativeNeighbors::rebuild_count)
        .def_property_readonly("refresh_count",&NativeNeighbors::refresh_count)
        .def_property_readonly("max_neighbors",&NativeNeighbors::max_neighbors);
}
