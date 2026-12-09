#!/usr/bin/env bash
# Compile a trained ONNX model into C files for TI's surface-classification CCS project.
# Usage: ./compile_tvm.sh my_Linear_model.onnx  [out_dir]
# Needs TI's TVM (tvmc) on Linux; we used a Python 3.10 virtual environment.
# The ONNX input must be named "input.1" (the firmware uses inputs.input_1).
set -euo pipefail
ONNX=${1:?give the .onnx file}
OUT=${2:-model}
WORK=$(mktemp -d)
tvmc compile --target="c" --target-c-mcpu=cortex-m4 --runtime=crt --executor=aot \
  --executor-aot-interface-api=c --executor-aot-unpacked-api=1 \
  --pass-config tir.disable_vectorize=1 --pass-config tir.usmp.enable=1 \
  --output-format=mlf -o "$WORK/model.tar" "$ONNX"
tar -xf "$WORK/model.tar" -C "$WORK"
mkdir -p "$OUT"
# Replace TVM runtime headers with the tiny stand-in, so CCS needs no TVM runtime.
for f in default_lib0.c default_lib1.c; do
  sed -e 's|#include "tvm/runtime/c_runtime_api.h"|#include "tvm_min.h"|' \
      -e '/#include "tvm\/runtime\/c_backend_api.h"/d' \
      "$WORK/codegen/host/src/$f" > "$OUT/$f"
done
cp "$WORK/codegen/host/include/tvmgen_default.h" "$OUT/"
cat > "$OUT/tvm_min.h" <<'H'
/* Minimal stand-in for TVM's c_runtime_api.h / c_backend_api.h.
 * The generated model code only needs TVM_DLL and the stdint types. */
#ifndef TVM_MIN_H_
#define TVM_MIN_H_
#include <stdint.h>
#include <stddef.h>
#ifndef TVM_DLL
#define TVM_DLL
#endif
#endif
H
printf '!<arch>\n' > "$OUT/mod.a"   # empty archive; the CCS project expects the file to exist
echo "Done: copy the 5 files in $OUT/ into the CCS project's model folder (not Debug/model), then Rebuild."
