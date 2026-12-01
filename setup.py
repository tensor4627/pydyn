import os
import sys
import subprocess
from pathlib import Path
from setuptools import setup, find_packages
from setuptools.command.build_ext import build_ext
from setuptools import Extension

NATIVE_NPT = "pydyn.dynamics._native_npt"
NATIVE_DEVICE = "pydyn.dynamics._native_device"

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

        if not self.inplace:
            # Do not copy binaries from a previous wheel's optional targets.
            selected = {ext.name for ext in self.extensions}
            for name in (NATIVE_NPT, NATIVE_DEVICE):
                if name not in selected:
                    Path(self.get_ext_fullpath(name)).unlink(missing_ok=True)

        built_sources = set()
        for ext in self.extensions:
            project = ext.cmake_source_dir, os.path.dirname(self.get_ext_fullpath(ext.name))
            if project in built_sources:
                continue
            self.build_cmake(ext)
            built_sources.add(project)

    def build_cmake(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPython_EXECUTABLE={sys.executable}",
            *ext.cmake_options,
        ]
        if os.environ.get("CUDA_ARCHES"):
            cmake_args.append(f"-DCUDA_ARCHES={os.environ['CUDA_ARCHES']}")

        subprocess.check_call(["cmake", ext.cmake_source_dir] + cmake_args, cwd=build_temp)
        command = ["cmake", "--build", "."]
        if not os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL"):
            command += ["--parallel", "8"]
        subprocess.check_call(command, cwd=build_temp)

class CMakeExtension(Extension):
    def __init__(self, name, cmake_source_dir, *, cmake_options=()):
        super().__init__(name, sources=[])
        self.cmake_source_dir = cmake_source_dir
        self.cmake_options = cmake_options

# Define the extension module
ext_modules = [
    CMakeExtension(
        "pydyn.neighbors.libneighbor",  # Python module name
        cmake_source_dir=os.path.abspath("pydyn/neighbors")  # CMakeLists.txt所在目录
    )
]

# Resident device execution uses both native extensions from the same CMake build.
build_device = os.environ.get("PYDYN_BUILD_NATIVE_DEVICE") == "1"
if build_device or os.environ.get("PYDYN_BUILD_NATIVE_NPT") == "1":
    native_source = os.path.abspath("pydyn/dynamics/native")
    torch_option = "ON" if build_device else "OFF"
    ext_modules.append(CMakeExtension(NATIVE_NPT,
        cmake_source_dir=native_source, cmake_options=(f"-DPYDYN_WITH_TORCH={torch_option}",)))
    if build_device:
        ext_modules.append(CMakeExtension(NATIVE_DEVICE, cmake_source_dir=native_source))

setup(
    name="pydyn",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
