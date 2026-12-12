from ultralytics import YOLO
import wandb
import os
wandb.login('must',"875950208b1801d5ee0ea5b4bb56dfa8836d8f91")

# build a new model from scratch
# model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--batch', type=int, help='batch size', default=8)
    parser.add_argument('--size', type=str, help='model size', default='tiny')
    parser.add_argument('--useWeights', type=bool, help='use weights', default=False)
    parser.add_argument('--cc', type=bool, help='colour correction', default=False)
    parser.add_argument('--resolution', type=int, help='resolution', default=1024)

    args = parser.parse_args()

    batch_size = args.batch
    model_scale = args.size
    use_weights = args.useWeights
    colour_correction = args.cc
    res = args.resolution

    print('Got use weights option:',use_weights)

   

    slurmId = os.environ.get('SLURM_JOB_ID')
    slurmId = 'local' if slurmId is None else slurmId

    try:
        weights = f'yolov8{model_scale}.pt'
        weightExtension = 'pretrained'
        if not use_weights:
            #   weights = '""'
              weightExtension = 'noWeights'
              
        data_file = 'AmphoraPlainCC' if colour_correction else 'AmphoraPlain'
        ccExtension = '-CC' if colour_correction else ''


        model_name = f"yolov8{model_scale}.yaml" if not use_weights else f"yolov8{model_scale}.pt"
        

        # Load a model
        model = YOLO(model_name)
        # Use the model
        
        model.train(
            data=data_file+'.yaml',
            epochs=200,
            imgsz=res,
            resume=False,
            batch=batch_size,  # train 300 epochs
            name=f"A2-RGB-PLAIN-v8-ReallyNoAugments-res{res}x-{model_scale}-{weightExtension}{ccExtension}-SLRM{slurmId}_",
            augment=False,
            pretrained=use_weights,
        )
        # Validate the model
        metrics = model.val(split='val')  # run validation on 'val'
        print(f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}')
        print(f'Validation set map(50-95) per category: {metrics.box.maps}')
        
        print('Testing...')
        # Test the model
        metrics = model.val(split='test')  # run validation on 'test'
        print(f'\n\n\n\nTest set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}')
        print(f'Test set map(50-95) per category: {metrics.box.maps}')
        
        
        
        # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
        # path = model.export(format="onnx")  # export the model to ONNX format
    finally:
        # print('cleaning')
        # os.chdir('/opt/local/data/')
        # shutil.rmtree('ezam0038')
        print('done')