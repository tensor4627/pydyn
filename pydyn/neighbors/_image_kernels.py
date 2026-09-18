"""Current FP64 geometry of an integer-image Verlet list."""
import cupy as cp


image_geometry = cp.ElementwiseKernel(
    "raw float64 r, raw float64 h, raw int32 src, raw int32 dst, "
    "raw int64 images, float64 cutoff2, bool half",
    "bool active, float64 sx, float64 sy, float64 sz, float64 distance2",
    r"""
    long long a = images[3*i], b = images[3*i+1], c = images[3*i+2];
    sx = (a*h[0] + b*h[3]) + c*h[6];
    sy = (a*h[1] + b*h[4]) + c*h[7];
    sz = (a*h[2] + b*h[5]) + c*h[8];
    double dx = (r[3*dst[i]] - r[3*src[i]]) + sx;
    double dy = (r[3*dst[i]+1] - r[3*src[i]+1]) + sy;
    double dz = (r[3*dst[i]+2] - r[3*src[i]+2]) + sz;
    bool keep = !half || src[i] < dst[i] || (src[i] == dst[i] &&
        (a > 0 || (a == 0 && b > 0) || (a == 0 && b == 0 && c > 0)));
    distance2 = (dx*dx + dy*dy) + dz*dz;
    active = keep && distance2 < cutoff2;
    """,
    "pydyn_integer_image_geometry", options=("--fmad=false",),
)
