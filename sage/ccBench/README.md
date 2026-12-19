# Network emulator and traces

ReGuard uses the [ccBench](https://github.com/Soheil-ab/ccBench) traces and a modified [Mahimahi](https://github.com/ravinet/mahimahi) build. The bundled source includes the `mm-adv-net` frontend. The patch files document the original ccBench changes already present in the source.

Please follow [Sage setup](../README.md) to build the emulator. The trace split utility reads `traces/` here and `sage/traces/` at the framework level. It qualifies trace names by source to preserve distinct episodes.

See the [ccBench license](copyright) and [Mahimahi license](mahimahi/COPYING).
