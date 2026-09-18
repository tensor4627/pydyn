"""Checked build-snapshot adaptation of GPUMD Box arguments to device views."""
import re


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Unsupported GPUMD device-box layout: {old[:70]!r}")
    return text.replace(old, new)


def patch_device_box(path, text):
    if path == "model/box.cuh":
        text = replace_once(text, "  int pbc_x = 1;", """  // PyDyn owns these device buffers; host fields only route kernel launches.
  const Box* pydyn_device_box = nullptr;
  const void* pydyn_expanded_box = nullptr;
  int pydyn_bins[3] = {1, 1, 1};
  bool pydyn_small = false;
  bool pydyn_rebuild = false;
  int pbc_x = 1;""")
    if path == "model/box.cu":
        marker = "bool Box::get_num_bins(const double rc, int num_bins[])\n{"
        text = replace_once(text, marker, marker + """
  if (pydyn_device_box) {
    for (int i = 0; i < 3; ++i) num_bins[i] = pydyn_bins[i];
    return false; // only the ordinary NEP global cell-list route uses this view
  }
""")
    if path == "force/nep.cuh":
        text = replace_once(text, "private:\n  ParaMB paramb;", """public:
  bool pydyn_external = false;
  int pydyn_external_capacity = 0;
  const ParaMB& pydyn_parameters() const { return paramb; }
  void pydyn_compute_external(Box& box, const GPU_Vector<int>& types,
    const GPU_Vector<double>& positions, GPU_Vector<double>& energy,
    GPU_Vector<double>& force, GPU_Vector<double>& virial) {
    pydyn_external = true;
    try { compute_small_box(box, types, positions, energy, force, virial); }
    catch (...) { pydyn_external = false; throw; }
    pydyn_external = false;
  }
private:
  ParaMB paramb;""")
        text = replace_once(text, "  struct ExpandedBox {", """  double pydyn_bin_width() const { return 0.5 * (rc + neighbor.pydyn_skin()); }
  struct ExpandedBox {
    const ExpandedBox* pydyn_device_box = nullptr;""")
    if path == "force/neighbor.cuh":
        text = replace_once(text, "  GPU_Vector<int> NN, NL;", "  double pydyn_skin() const { return skin; }\n  GPU_Vector<int> NN, NL;")
    if path == "force/nep.cu":
        # Retain original force/descriptor kernels, supply explicit image vectors
        # externally instead of invoking the O(N^2) small-box neighbor search.
        old = "  const int big_neighbor_size = 2000;\n  const int size_x12 = type.size() * big_neighbor_size;"
        if text.count(old) != 2:
            raise RuntimeError("Unsupported GPUMD small-box stride layout")
        text = text.replace(old, "  const int big_neighbor_size = pydyn_external ? pydyn_external_capacity : 2000;\n  const int size_x12 = type.size() * big_neighbor_size;")
        pattern = r'  find_neighbor_list_small_box<<<grid_size, BLOCK_SIZE>>>\(.*?\);\n  GPU_CHECK_KERNEL'
        text, count = re.subn(pattern, lambda m: "  if (!pydyn_external) {\n" + m[0] + "\n  }", text, flags=re.S)
        if count != 2:
            raise RuntimeError("Unsupported GPUMD small-box neighbor call layout")
        marker = "static bool get_expanded_box(const double rc, const Box& box, NEP::ExpandedBox& ebox)\n{"
        text = replace_once(text, marker, marker + """
  if (box.pydyn_device_box) {
    ebox.pydyn_device_box = static_cast<const NEP::ExpandedBox*>(box.pydyn_expanded_box);
    return box.pydyn_small;
  }
  ebox.pydyn_device_box = nullptr;
""")
        # Diagnostic only: remove periodic full-neighbor-count downloads and CWD I/O.
        pattern = r'  static int num_calls = 0;\n  if \(num_calls\+\+ % 1000 == 0\) \{.*?    output_file.close\(\);\n  \}'
        text, count = re.subn(pattern, "  // PyDyn: no neighbor.out or diagnostic host downloads.", text, flags=re.S)
        if count != 4:
            raise RuntimeError("Unsupported GPUMD neighbor diagnostic layout")
    if path == "force/neighbor.cu":
        text = replace_once(text,
            "  if (is_first_time || check_atom_distance(box, x, y, z)) {",
            "  if (is_first_time || box.pydyn_rebuild || check_atom_distance(box, x, y, z)) {")

    expected = {"force/nep.cu": 6, "force/neighbor.cu": 7,
                "force/potential.cu": 2, "force/nep_small_box.cuh": 1}
    if path in expected:
        count = 0
        def kernel(match):
            nonlocal count
            header = match.group(0)
            if "const Box box," not in header:
                return header
            count += 1
            header = header.replace("const Box box,", "const Box box_argument,")
            body = "\n  const Box& box = box_argument.pydyn_device_box ? *box_argument.pydyn_device_box : box_argument;\n"
            if "const NEP::ExpandedBox ebox," in header:
                header = header.replace("const NEP::ExpandedBox ebox,", "const NEP::ExpandedBox ebox_argument,")
                body += "  const NEP::ExpandedBox& ebox = ebox_argument.pydyn_device_box ? *ebox_argument.pydyn_device_box : ebox_argument;\n"
            return header + body
        text = re.sub(r'__global__\s+void\s+\w+\s*\([^{}]*\)\s*\{', kernel, text)
        if count != expected[path]:
            raise RuntimeError(f"Unsupported GPUMD Box kernel layout: {path}: {count}")
    return text
