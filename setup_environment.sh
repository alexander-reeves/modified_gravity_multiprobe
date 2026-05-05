#!/bin/bash
# Environment setup file for multiprobe_framework jobs
# This contains all the environment setup from new_stack_setup alias

echo "=== SOURCE FILE STARTING ==="
echo "Current LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "Current working directory: $(pwd)"

# Load the stack environment
echo "Loading stack module..."
module load stack

# Source the init script
echo "Sourcing init script..."
source /cluster/project/refregier/areeves/init.sh

# Set up module path
export MODULEPATH=/cluster/project/refregier/areeves/spack/share/spack/lmod/:$MODULEPATH

# Set up library paths for pymaster and its dependencies
echo "Setting up LD_LIBRARY_PATH..."
export LD_LIBRARY_PATH=/cluster/work/refregier/alexree/local_lib:/cluster/work/refregier/alexree/cfitsio_install/lib:/cluster/software/stacks/2025-06/linux-ubuntu22.04-x86_64_v3/gcc-12.2.0/gsl-2.8-y6etteo2bzixgwbeterm7ltuv5abk6yu/lib:/cluster/software/stacks/2025-06/linux-ubuntu22.04-x86_64_v3/gcc-12.2.0/fftw-3.3.10-7ychwvkbuk6hkyx7e2gtkfjwxwtdyq24/lib:$LD_LIBRARY_PATH

# Set up PKG_CONFIG_PATH so pkg-config can find cfitsio.pc and fftw3.pc
echo "Setting up PKG_CONFIG_PATH..."
export PKG_CONFIG_PATH=/cluster/work/refregier/alexree/cfitsio_install/lib/pkgconfig:$PKG_CONFIG_PATH
# FFTW pkg-config path will be set after module is loaded

# Set up CFLAGS, LDFLAGS, and CPPFLAGS for cfitsio compilation
# This ensures compile and link flags are available even if pkg-config isn't used
# CPPFLAGS is critical for preprocessor includes (used by configure scripts)
export CPPFLAGS="-I/cluster/work/refregier/alexree/cfitsio_install/include ${CPPFLAGS:-}"
export CFLAGS="-I/cluster/work/refregier/alexree/cfitsio_install/include ${CFLAGS:-}"
export CXXFLAGS="-I/cluster/work/refregier/alexree/cfitsio_install/include ${CXXFLAGS:-}"
export LDFLAGS="-L/cluster/work/refregier/alexree/cfitsio_install/lib ${LDFLAGS:-}"

# Also set LIBS to ensure linking works (some configure scripts check this)
export LIBS="-lcfitsio ${LIBS:-}"

# Load required modules
echo "Loading modules..."
module load gsl
module load gcc/12.2.0
module load openmpi/4.1.7
module load fftw/3.3.10-7ychwvk
module load libtool/2.4.7

# Update PKG_CONFIG_PATH and LDFLAGS for FFTW after module is loaded
# FFTW module should set FFTW_DIR or similar, but we also ensure LDFLAGS includes it
if [ -n "$FFTW_DIR" ]; then
    export PKG_CONFIG_PATH=$FFTW_DIR/lib/pkgconfig:$PKG_CONFIG_PATH
    export LDFLAGS="-L$FFTW_DIR/lib ${LDFLAGS:-}"
    export CPPFLAGS="-I$FFTW_DIR/include ${CPPFLAGS:-}"
fi

# Change to the project directory
cd /cluster/work/refregier/alexree/multiprobe_framework

echo "=== ENVIRONMENT SETUP COMPLETE ==="
echo "Final LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "Final working directory: $(pwd)"
echo "Checking if cfitsio library exists:"
ls -la /cluster/work/refregier/alexree/cfitsio_install/lib/libcfitsio*
echo "Checking if GSL library exists:"
ls -la /cluster/software/stacks/2025-06/linux-ubuntu22.04-x86_64_v3/gcc-12.2.0/gsl-2.8-y6etteo2bzixgwbeterm7ltuv5abk6yu/lib/libgsl*
echo "Verifying pkg-config can find cfitsio:"
pkg-config --modversion cfitsio 2>&1 || echo "WARNING: pkg-config cannot find cfitsio"
echo "Final PKG_CONFIG_PATH: $PKG_CONFIG_PATH"
echo "Final CPPFLAGS: $CPPFLAGS"
echo "Final CFLAGS: $CFLAGS"
echo "Final LDFLAGS: $LDFLAGS"
