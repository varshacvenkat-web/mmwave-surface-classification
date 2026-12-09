// tvm target: c -keys=arm_cpu,cpu -mcpu=cortex-m4
#define TVM_EXPORTS
#include "tvm_min.h"

#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_log_divide_multiply_add(float* p0, float* T_add, uint8_t* global_const_workspace_2_var, uint8_t* global_workspace_3_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add(float* p0, float* T_add, uint8_t* global_const_workspace_4_var, uint8_t* global_workspace_5_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add_1(float* p0, float* T_add, uint8_t* global_const_workspace_6_var, uint8_t* global_workspace_7_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_sigmoid(float* p0, float* T_sigmoid, uint8_t* global_const_workspace_8_var, uint8_t* global_workspace_9_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default___tvm_main__(float* input_1_buffer_var, float* output_buffer_var, uint8_t* global_const_workspace_0_var, uint8_t* global_workspace_1_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL float logf(float);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL float expf(float);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_log_divide_multiply_add(float* p0, float* T_add, uint8_t* global_const_workspace_2_var, uint8_t* global_workspace_3_var) {
  void* fused_log_divide_multiply_constant_let = (&(global_const_workspace_2_var[40192]));
  void* fused_log_constant_let = (&(global_const_workspace_2_var[41616]));
  for (int32_t ax1_outer = 0; ax1_outer < 32; ++ax1_outer) {
    for (int32_t ax1_inner = 0; ax1_inner < 4; ++ax1_inner) {
      if (((ax1_outer * 4) + ax1_inner) < 125) {
        int32_t cse_var_1 = ((ax1_outer * 4) + ax1_inner);
        T_add[cse_var_1] = (((logf(p0[cse_var_1]) / ((float*)fused_log_constant_let)[0]) * 1.000000e+01f) + ((float*)fused_log_divide_multiply_constant_let)[cse_var_1]);
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add(float* p0, float* T_add, uint8_t* global_const_workspace_4_var, uint8_t* global_workspace_5_var) {
  void* fused_nn_contrib_dense_pack_add_nn_relu_constant_let = (&(global_const_workspace_4_var[40960]));
  void* fused_nn_contrib_dense_pack_constant_let = (&(global_const_workspace_4_var[40704]));
  void* fused_constant_let = (&(global_const_workspace_4_var[0]));
  for (int32_t ax1_outer_ax0_outer_fused = 0; ax1_outer_ax0_outer_fused < 4; ++ax1_outer_ax0_outer_fused) {
    void* compute_let = (&(global_workspace_5_var[768]));
    void* compute_global_let = (&(global_workspace_5_var[832]));
    for (int32_t y_inner_outer_x_inner_outer_fused = 0; y_inner_outer_x_inner_outer_fused < 2; ++y_inner_outer_x_inner_outer_fused) {
      for (int32_t x_c_init = 0; x_c_init < 8; ++x_c_init) {
        ((float*)compute_global_let)[x_c_init] = 0.000000e+00f;
      }
      for (int32_t k_outer = 0; k_outer < 125; ++k_outer) {
        for (int32_t x_c = 0; x_c < 8; ++x_c) {
          ((float*)compute_global_let)[x_c] = (((float*)compute_global_let)[x_c] + (p0[k_outer] * ((float*)fused_constant_let)[((((ax1_outer_ax0_outer_fused * 2000) + (y_inner_outer_x_inner_outer_fused * 1000)) + (k_outer * 8)) + x_c)]));
        }
      }
      for (int32_t x_inner_inner = 0; x_inner_inner < 8; ++x_inner_inner) {
        ((float*)compute_let)[((y_inner_outer_x_inner_outer_fused * 8) + x_inner_inner)] = ((float*)compute_global_let)[x_inner_inner];
      }
    }
    for (int32_t ax1_inner_outer = 0; ax1_inner_outer < 2; ++ax1_inner_outer) {
      for (int32_t ax1_inner_inner = 0; ax1_inner_inner < 8; ++ax1_inner_inner) {
        int32_t cse_var_2 = (ax1_inner_outer * 8);
        int32_t cse_var_1 = (((ax1_outer_ax0_outer_fused * 16) + cse_var_2) + ax1_inner_inner);
        float v_ = ((float*)compute_let)[(cse_var_2 + ax1_inner_inner)] + ((float*)fused_nn_contrib_dense_pack_constant_let)[cse_var_1];
        T_add[cse_var_1] = (((v_) > (0.000000e+00f) ? (v_) : (0.000000e+00f)) + ((float*)fused_nn_contrib_dense_pack_add_nn_relu_constant_let)[cse_var_1]);
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add_1(float* p0, float* T_add, uint8_t* global_const_workspace_6_var, uint8_t* global_workspace_7_var) {
  void* fused_nn_contrib_dense_pack_add_nn_relu_constant_1_let = (&(global_const_workspace_6_var[41344]));
  void* fused_nn_contrib_dense_pack_constant_1_let = (&(global_const_workspace_6_var[41216]));
  void* fused_constant_1_let = (&(global_const_workspace_6_var[32000]));
  for (int32_t ax1_outer_ax0_outer_fused = 0; ax1_outer_ax0_outer_fused < 4; ++ax1_outer_ax0_outer_fused) {
    void* compute_global_let = (&(global_workspace_7_var[896]));
    for (int32_t x_c_init = 0; x_c_init < 8; ++x_c_init) {
      ((float*)compute_global_let)[x_c_init] = 0.000000e+00f;
    }
    for (int32_t k_outer = 0; k_outer < 64; ++k_outer) {
      for (int32_t x_c = 0; x_c < 8; ++x_c) {
        ((float*)compute_global_let)[x_c] = (((float*)compute_global_let)[x_c] + (p0[k_outer] * ((float*)fused_constant_1_let)[(((ax1_outer_ax0_outer_fused * 512) + (k_outer * 8)) + x_c)]));
      }
    }
    for (int32_t ax1_inner_inner = 0; ax1_inner_inner < 8; ++ax1_inner_inner) {
      int32_t cse_var_1 = ((ax1_outer_ax0_outer_fused * 8) + ax1_inner_inner);
      float v_ = ((float*)compute_global_let)[ax1_inner_inner] + ((float*)fused_nn_contrib_dense_pack_constant_1_let)[cse_var_1];
      T_add[cse_var_1] = (((v_) > (0.000000e+00f) ? (v_) : (0.000000e+00f)) + ((float*)fused_nn_contrib_dense_pack_add_nn_relu_constant_1_let)[cse_var_1]);
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_nn_contrib_dense_pack_add_sigmoid(float* p0, float* T_sigmoid, uint8_t* global_const_workspace_8_var, uint8_t* global_workspace_9_var) {
  void* fused_nn_contrib_dense_pack_constant_2_let = (&(global_const_workspace_8_var[41600]));
  void* fused_constant_2_let = (&(global_const_workspace_8_var[41472]));
  void* compute_global_let = (&(global_workspace_9_var[896]));
  ((float*)compute_global_let)[0] = 0.000000e+00f;
  for (int32_t k_outer = 0; k_outer < 32; ++k_outer) {
    ((float*)compute_global_let)[0] = (((float*)compute_global_let)[0] + (p0[k_outer] * ((float*)fused_constant_2_let)[k_outer]));
  }
  T_sigmoid[0] = (1.000000e+00f / (1.000000e+00f + expf((0.000000e+00f - (((float*)compute_global_let)[0] + ((float*)fused_nn_contrib_dense_pack_constant_2_let)[0])))));
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default___tvm_main__(float* input_1_buffer_var, float* output_buffer_var, uint8_t* global_const_workspace_0_var, uint8_t* global_workspace_1_var) {
  void* sid_1_let = (&(global_workspace_1_var[0]));
  void* sid_2_let = (&(global_workspace_1_var[512]));
  void* sid_3_let = (&(global_workspace_1_var[768]));
  if (tvmgen_default_fused_log_divide_multiply_add(input_1_buffer_var, sid_1_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add(sid_1_let, sid_2_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_nn_contrib_dense_pack_add_nn_relu_add_1(sid_2_let, sid_3_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_nn_contrib_dense_pack_add_sigmoid(sid_3_let, output_buffer_var, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  return 0;
}

