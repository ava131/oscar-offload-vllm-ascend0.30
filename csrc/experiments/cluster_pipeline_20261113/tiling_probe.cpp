// CPU-only observation of the compiler-derived SDK reservation; no device run.
#include "../../kernels/attention_cv_official_resident_cluster4.cpp"
#include <iostream>
int main() {
  std::cout << "{\"base_m\":" << kCubeConfig.baseM
    << ",\"base_n\":" << kCubeConfig.baseN << ",\"base_k\":" << kCubeConfig.baseK
    << ",\"sdk_l1_bytes\":" << kCubeConfig.shareL1Size
    << ",\"external_b1_bytes\":262144,\"total_l1_bytes\":" << kCubeConfig.shareL1Size+262144
    << ",\"physical_l1_bound_bytes\":524288,\"sdk_l0c_bytes\":" << kCubeConfig.shareL0CSize
    << ",\"usable_l1_bound_bytes\":" << AscendC::TOTAL_L1_SIZE
    << ",\"depth_a1\":" << kCubeConfig.depthA1 << ",\"depth_b1\":" << kCubeConfig.depthB1
    << ",\"db_l0a\":" << kCubeConfig.dbL0A << ",\"db_l0b\":" << kCubeConfig.dbL0B
    << "}\n";
}
