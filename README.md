# LSCARegNet


## 基本施工完毕，已公布数据集下载链接，已刊登。

有任何关于配准的问题，请私信我（B站账号：暑假作业多了）或者知乎（知乎账号：妹儿真红）或者配准萌新群滴我（QQ一群：869211738；二群：929134506）。
后期会上传所有代码，包括数据集预处理代码和处理好的数据集。

数据集预处理流程代码见
```
https://github.com/MischiefGhostOgre/LungRegistrationFromZero
```
文字教程见

```
https://www.bilibili.com/read/cv44002523/?jump_opus=1
https://zhuanlan.zhihu.com/p/1957527416147796432
```


训练（Train），您要把项目的数据集地址替换为正确的位置，脑部训练没啥好说的。肺部训练，case_id_test1和case_id_test2表示测试的案例，而case_id_val表示验证的案例。特别的，case_id_val这里的0代表Case10。
```
python train_brain.py --model_name ours --gpu_id 0 --aug
python train_lung.py --model_name ours --gpu_id 0 --case_id_test1 7 --case_id_test2 8 --case_id_val 0 --aug
```
验证（Validation），注意，训练的时候会将每一个pt文件均保存，所以，您需要一边训练，一边验证，把多余的权重文件删掉。而且你要指定正确的测试数据的位置。
```
python val_brain.py --model_name ours --gpu_id 1
python val_lung.py --model_name ours --case_id_val 0 --gpu_id 1
```
测试（Test）,指定您在验证集上发挥最佳模型权重来测试。
```
python test_brain.py --load_model /xxx/xxx/best.pt
python test_lung.py --load_model /xxx/xxx/best.pt --case_id 7
```



## 参考引用
```
[1] 郭逸凡,蒋婷,彭宽宽,等.LSCA-RegNet：基于线性局部窗口交叉注意力机制的可变形图像配准网络[J].四川师范大学学报(自然科学版),2027,50(1):83-94.
```
## 已处理好数据集下载，后续根据反馈，考虑公开训练好的模型权重文件。
处理好数据集（DirLab），脑部数据集到处都是，我也是用其他人的，就不贴了。
```
https://pan.quark.cn/s/00ea7aab04de?pwd=1iYT
```
----------------------
给自己画的图形化摘要




![image](https://github.com/MischiefGhostOgre/LSCARegNet/blob/main/images/abstract.png)



----------------------

![image](https://github.com/MischiefGhostOgre/LSCARegNet/blob/main/images/Fig3.svg)
* 图3 在三个数据集的验证集上结果
* （A） OASIS数据集 （B） IXI数据集 （C） DirLab数据集
* Fig.3 Results on validation sets of three datasets

--------------------------


![image](https://github.com/MischiefGhostOgre/LSCARegNet/blob/main/images/Fig4.svg)
* 图4 不同模型在脑部数据集上的可视化结果
* Fig.4 Visualization results of different models on brain datasets

---------------------


![image](https://github.com/MischiefGhostOgre/LSCARegNet/blob/main/images/Fig5.svg)
* 图5 不同模型在肺部数据集上的可视化结果
* Fig.5 Visualization results of different models on lung datasets

----------------------

* 表3 在LPBA据集上性能
* Tab.3 Performance results on LPBA dataset


Methods	| Avg. DSC | 	%Jet(J_ϕ) ≤0	| Cost Time
---- | ---- | ----- |----
SyN	| 0.705(0.018) | 	<0.01 |	36.8
VoxelMorph	| 	0.635(0.048)	| 	<0.01 | 	0.15
TransMorph	| 	0.671(0.023)	| 	0.37  | 	0.35
TransMatch	| 	0.643(0.026)	| 	0.28  | 	0.42
ModeT     	| 	0.696(0.024)	| 	0.03  | 	0.63
UTSRMorph	  | 	0.666(0.021)	| 	0.14  | 	0.22
Ours      	| 	0.714(0.020)	| 	<0.01 | 	0.27

----------------------

* 表5 在DirLab数据集上性能 (TRE单位：毫米)
* Tab.5 Performance results on DirLab dataset（TRE unit: mm）


Cases  | Case 7 | Case 8 | .
-------- | ----- | ------- | ---
Methods  | Avg. TRE | Avg. TRE | Cost times
Initial  | 11.03(7.40)	|	15.00(9.01) | -
SyN      | 2.00(1.20)	  |	1.76(1.38) | 15.7
VoxelMorph | 3.96(3.71)	|	7.82(6.93) | 0.10
TransMorph | 2.27(1.44)	|	3.37(2.36) | 0.23
TransMatch | 1.79(1.12)	|	3.38(2.65) | 0.24
ModeT      | 1.64(1.00)	| 2.83(2.14) | 0.44
UTSRMorph  | 4.11(2.57)	|	7.50(6.39) | 0.13
Ours       | 1.60(1.25)	|	1.65(1.34) | 0.20

## 其他
尽管文中没有披露严格区分训练、验证、测试的其他案例的测试结果。但实际上，我们也同样得到了结果，只不过审稿人并未要求我们写出。
在后续的工作中，这个数据将被完全展示，这里是部分结果：


| Avg. TRE | Case 1 | Case 2 | Case 3 | Case 4 | Case 5 | Case 6 | Case 9 | Case 10 |
|---|---|---|---|---|---|---|---|---|
| Initial | 3.89(2.77) | 4.34(3.90) | 6.94(4.05) | 9.83(4.85) | 7.48(5.50) | 10.89(6.96) | 7.92(3.97) | 7.30(6.34) |
| Ours | 1.20(0.59) | 1.22(0.58) | 1.31(0.67) | 1.64(1.01) | 1.61(1.24) | 1.42(0.82) | 1.29(0.69) | 1.38(0.88) |


![image](https://github.com/MischiefGhostOgre/LSCARegNet/blob/main/images/Fig_unsee.jpg)

所有案例对应的可视化3D图（实际上，由于这个工作距离现在太过于久远了，我已经忘了这是哪个时期可视化的。是否是当时训练模型的结果。不过看样子基本上算。）

## 致谢
本工作建立在VoxelMorph、ModeT、FLatten Transformer、TransMorph、KeyMorph等基础上。
感谢他们的工作、代码和论文对我们的帮助。
也感谢编辑部和匿名审稿人的无私帮助。
