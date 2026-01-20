# intelligent-application-system
智能应用系统设计
由于上传文件大小限制，使用该系统需先进行训练
使用命令：
python -u train.py --train_file data/train.json --eval_file data/dev.json --model_name bert-base-uncased --model_type nli --loss_type label_smoothing --output_dir ./smoothing
其中loss_type支持focal、ce、label_smoothing三个参数
进行训练，训练完成后即可获得best_model的文件夹
运行APP.py
传入该文件夹即可使用该系统
我提供了100个不同格式的合同文件，供测试使用
