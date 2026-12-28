// src/models/qwen4exp/kernels/hc_read_ada_a3b.cu - the hyper-connection read on compute capability 8.9 (hc_read_ada.cu)
// built at Qwen4-35B-A3B's widths (2048 / hc_lr 256); hc_read_ada hands a read of that width here.
#define HC_ADA_N 2048
#define HC_ADA_LR 256
#define HC_ADA_KUPSF4 1
#define HC_ADA_VARIANT 1
#include "hc_read_ada.cu"
