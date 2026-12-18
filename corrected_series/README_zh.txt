实验性停止准则
保留原来的相对预条件残差条件，并要求三角形内部递推残差 RMS 小于 1e-5。
RMS 使用面积加权平方和除以三角形面积 0.5 后开方。
程序另行从最终解重新计算内部离散残差。该检查不能代替与精确解的比较。
最多运行 2000 次迭代。若显示 converged: NO 或出现 PCG breakdown，结果不可用作收敛性能数据。
即使显示 yes，也需要检查重新计算的残差，递推残差可能与真实残差不同。
在 Polus 上编译运行后再决定是否扩展到大网格。本地未验证 CUDA 编译或收敛。
编译
source /polusfs/setenv/setup.SMPI
make -f Makefile.gcc aligned_seq
make -f Makefile.cuda
提交
bsub < run_check.lsf
查看
cat corrected_check.out
cat corrected_check.err
