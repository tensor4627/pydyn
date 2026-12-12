import os
import sys
import subprocess
from setuptools import setup, find_packages
from setuptools.command.build_ext import build_ext
from setuptools import Extension

class CMakeBuild(build_ext):
    """
    A custom build extension for running CMake in a subdirectory.
    """
    def run(self):
        # Make sure CMake is available
        try:
            subprocess.check_call(["cmake", "--version"])
        except Exception:
            raise RuntimeError("CMake must be installed to build the extensions")

        built_sources = set()
        for ext in self.extensions:
            # One CMake project can supply multiple setuptools extensions.
            if ext.cmake_source_dir in built_sources:
                continue
            self.build_cmake(ext)
            built_sources.add(ext.cmake_source_dir)

    def build_cmake(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPython_EXECUTABLE={sys.executable}",
        ] + ext.cmake_options
        if os.environ.get("CUDA_ARCHES"):
            cmake_args.append(f"-DCUDA_ARCHES={os.environ['CUDA_ARCHES']}")

        subprocess.check_call(["cmake", ext.cmake_source_dir] + cmake_args, cwd=build_temp)
        build_args = ["cmake", "--build", "."]
        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
            build_args += ["--parallel", "8"]
        subprocess.check_call(build_args, cwd=build_temp)

class CMakeExtension(Extension):
    def __init__(self, name, cmake_source_dir="", *, cmake_options=()):
        super().__init__(name, sources=[])
        self.cmake_source_dir = cmake_source_dir
        self.cmake_options = list(cmake_options)

# Define the extension module
ext_modules = [
    CMakeExtension(
        "pydyn.neighbors.libneighbor",  # Python module name
        cmake_source_dir=os.path.abspath("pydyn/neighbors")  # CMakeLists.txt所在目录
    )
]

# The Torch device build also needs the native graph and integration extension.
with_torch = os.environ.get("PYDYN_WITH_TORCH", "").upper() in ("1", "ON")
if with_torch or os.environ.get("PYDYN_BUILD_NATIVE_NPT") == "1":
    native_source = os.path.abspath("pydyn/dynamics/native")
    torch_option = "-DPYDYN_WITH_TORCH=ON" if with_torch else "-DPYDYN_WITH_TORCH=OFF"
    ext_modules.append(CMakeExtension("pydyn.dynamics._native_npt", native_source,
                                      cmake_options=(torch_option,)))
    if with_torch:
        ext_modules.append(CMakeExtension("pydyn.dynamics._native_device", native_source))

setup(
    name="pydyn",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
