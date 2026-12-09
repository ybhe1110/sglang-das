"""Early multiprocessing bootstrap for an HTTP worker that runs on CPU."""

import os

if __name__ == "__mp_main__":
    os.environ["SGLANG_CPU_TOKENIZER_WORKER"] = "1"
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    # xgrammar imports TVM FFI. Its optional accelerator DLPack extension
    # calls torch.cuda.is_available() at import time, opening /dev/kfd.
    os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "1"
