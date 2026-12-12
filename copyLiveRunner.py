import wandb
wandb.login('must',"875950208b1801d5ee0ea5b4bb56dfa8836d8f91")
from ultralytics import YOLO
import os
import cv2

import shutil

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
    parser.add_argument('--channel', type=str, help='channel to use', default='BGR')
    parser.add_argument('--method', type=str, help='method to use', default=None)
    parser.add_argument('--tune', type=bool, help='tune', default=False)
    parser.add_argument('--quantized', type=bool, help='quantized', default=False)

    args = parser.parse_args()

    batch_size = args.batch
    model_scale = args.size
    use_weights = args.useWeights
    colour_correction = args.cc
    res = args.resolution
    
    method = args.method
    channel = args.channel
    
    tune_model = args.tune
    
    quantized = args.quantized
    
    # originalTrainImageLocation = r'opt/users/ezam0038/MSc/data/amphora/yolo-rescaled/train/images'
    originaDataLocation = r'/opt/users/ezam0038/MSc/data/amphora/yolo-rescaled/'
    
    if quantized and colour_correction:
        raise ValueError('Quantized and colour correction are mutually exclusive as of now')
    
    if colour_correction:
        originaDataLocation = originaDataLocation.replace('yolo-rescaled','yolo-rescaled-cc')
        
    if quantized:
        originaDataLocation = originaDataLocation.replace('yolo-rescaled','yolo-rescaled-quanta')
    
    # copy the original dataset to the local machine
    newParent = r'/opt/local/data/ezam0038/amphora/yolo-rescaled-map/'
    if os.path.exists(newParent):
        shutil.rmtree(newParent)
    
    
    # lock the parent folder to prevent access by other users
    os.makedirs(newParent)
    os.chmod(newParent, 0o700)
    # copy the original data to the new location
    shutil.copytree(originaDataLocation, newParent,dirs_exist_ok=True)
    
    # delete any .cache files
    from pathlib import Path
    for path in Path(newParent).rglob('*.cache'):
        print('Deleting:',path)
        os.remove(path)
        
    
    # to prevent accidents, lets remove og location code
    originaDataLocation = None
    
    allImages = []
    sets = ['train','val','test']
    for s in sets:
        allImages += os.listdir(os.path.join(newParent,s,'images'))
        
    print('Got all images:',len(allImages))
    
    
    # if needed, these are populated to map ImageName: depthMapLocation, which will be a grayscale map, that we will fit into the original images according to the channel configuration
    # example if BGS, then we will fit the saliency map into the Red channel of the BGR image
    # or if BGRS, then we will fit the saliency as an alpha channel, and the depth map, as an additional channel
    
    # if len(channel) > 3:
    #     raise ValueError('4+ channels are not yet implemented')
    # N_CHANNELS = os.environ.get('ULTRALYTICS_TRAINING_CHANNELS', 3)   # RGB images

    # set the environment variable to the number of channels
    os.environ['ULTRALYTICS_TRAINING_CHANNELS'] = len(channel)
    
    salmaps = {}
    depthmaps = {}
    
    if 's' in channel.lower():
        
        if method is None:
            raise ValueError('Method must be specified for saliency channel')
        
        saliencyMapLocation = '/opt/users/ezam0038/MSc/data/amphora/maps/saliency/'+method
        
        if not os.path.exists(saliencyMapLocation):
            raise ValueError(f'Method {method} not found in saliency map location: {saliencyMapLocation}')
        
        maps = os.listdir(saliencyMapLocation)
        
        mapNamesOnlly = [m.split('.')[0] for m in maps]
        imagesNamesOnly = [i.split('.')[0] for i in allImages]
        
        missingMaps = [i for i in imagesNamesOnly if i not in mapNamesOnlly]
        if len(missingMaps) > 0:
            raise ValueError(f'Missing Saliency maps for the following images: {missingMaps}')
    
    if 'd' in channel.lower():
    
        depthMapLocation = '/opt/users/ezam0038/MSc/data/amphora/maps/depth'
        
        if not os.path.exists(depthMapLocation):
            raise ValueError(f'Depth map location not found: {depthMapLocation}')
        
        depthMaps = os.listdir(depthMapLocation)
        
        depthMapNamesOnlly = [m.split('.')[0] for m in depthMaps]
        imagesNamesOnly = [i.split('.')[0] for i in allImages]
        
        missingMaps = [i for i in imagesNamesOnly if i not in depthMapNamesOnlly]
        if len(missingMaps) > 0:
            raise ValueError(f'Missing Depth maps for the following images: {missingMaps}')
        
    # create the new dataset
    # for each image, we will create a new image, with the saliency map fitted into the specified channel
    trainlist = os.listdir(os.path.join(newParent,'train','images'))
    vallist = os.listdir(os.path.join(newParent,'val','images'))
    testlist = os.listdir(os.path.join(newParent,'test','images'))
    
    for list, name in zip([trainlist,vallist,testlist],['train','val','test']):
        for newImage in list:
            #    we will be overwriting the original images, which is why we copied the original dataset to a new location
            # extract only the name of the image
            newImageName = newImage.split('.')[0]
            
            # load the original image
            imgLoc = os.path.join(newParent,name,'images',newImage)
            # print('Loading:',imgLoc)
            
            img = cv2.imread(imgLoc)
            # format is currently BGR
            
            B,G,R = cv2.split(img)
            
            S = None
            if 's' in channel.lower():
                salName = newImageName+'.png'
                
                S = cv2.imread(os.path.join(saliencyMapLocation,salName),cv2.IMREAD_GRAYSCALE)

                # we may have to upscale the saliency map to fit the original image
                if S.shape != B.shape:
                    S = cv2.resize(S,(B.shape[1],B.shape[0]),interpolation=cv2.INTER_CUBIC)
                    

            if 'd' in channel.lower():
                depthName = newImageName+'.png'
                
                D = cv2.imread(os.path.join(depthMapLocation,depthName),cv2.IMREAD_GRAYSCALE)
                if D.shape != B.shape:
                    D = cv2.resize(D,(B.shape[1],B.shape[0]),interpolation=cv2.INTER_CUBIC)
                    
            
            img_chans = []
            # start creating new image 
            # FLIP B and R because we are using BGR
            for c in channel.lower():
                if c == 'b':
                    img_chans.append(B)
                elif c == 'g':
                    img_chans.append(G)
                elif c == 'r':
                    img_chans.append(R)
                elif c == 's':
                    img_chans.append(S)
                elif c == 'd':
                    img_chans.append(D)
                    
            newImg = cv2.merge(img_chans)
            
            # save the new image
            cv2.imwrite(os.path.join(newParent,name,'images',newImage),newImg)
    
    

    print('Got use weights option:',use_weights)

    slurmID = os.environ['SLURM_JOB_ID']
    slurmID = 'local' if slurmID is None else slurmID
   



    try:
        weights = f'yolov8{model_scale}.pt'
        weightExtension = 'pretrained'
        if not use_weights:
            #   weights = '""'
              weightExtension = 'noWeights'
              
        data_file = '/opt/users/ezam0038/MSc/ultralytics-rgbd/ultralytics/cfg/datasets/AmphoraCustomLive'
        ccExtension = '-CC' if colour_correction else ''
        qunatizedExtension = '-Quantized' if quantized else ''


        model_config_name = f"yolov8{model_scale}.yaml"
        
        methodName = method if method is not None else ''
        model_friendly_name = f"A2-{channel}-4chanPretFixed-{methodName}-v8-ReallyNoAugments-res{res}x-{model_scale}-{weightExtension}{ccExtension}{qunatizedExtension}_SLRM{slurmID}_"
        

        # Load a model
        model = YOLO(model_config_name)
        # Use the model
        # if not use_weights else f"yolov8{model_scale}.pt"
        
        if use_weights:
            model = model.load(f"yolov8{model_scale}.pt")
        
        if not tune_model:
            
            model.train(
                data=data_file+'.yaml',
                epochs=200,
                imgsz=res,
                resume=False,
                batch=batch_size,  # train 300 epochs
                name=model_friendly_name,
                augment=False,
                pretrained=use_weights,
            )
            
        else:
            model_friendly_name = f"A2-{channel}-{methodName}-v8Tune-Augments-res{res}x-{model_scale}-{ccExtension}{qunatizedExtension}_SLRM{slurmID}_"

            
            model.tune(data=data_file+'.yaml',
                epochs=300,
                iterations=30,
                imgsz=res,
                optimizer='AdamW',
                batch=8,  # train 300 epochs
                name=model_friendly_name,
                # augment=False,
                # pretrained=use_weights,
                project='YoloV8Tune')
            
            
        print('='*50)
        print('Training complete')
        print('='*50)
        print('Validating...')
        # Validate the model
        metrics = model.val(split='val')  # run validation on 'val'
        print(f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}')
        print(f'Validation set map(50-95) per category: {metrics.box.maps}')
        

        
        print('Testing...')
        # Test the model
        test_metrics = model.val(split='test')  # run validation on 'test'
        print(f'\n\n\n\nTest set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}')
        print(f'Test set map(50-95) per category: {test_metrics.box.maps}')
        
                # save a txt file with the metrics under user
        destDir = '/opt/users/ezam0038/MSc/results/yolov8Quant/'
        
        if not quantized:
            destDir = destDir.replace('yolov8Quant','yolov8')
        
        if not os.path.exists(destDir):
            os.makedirs(destDir)
        
        destFile = os.path.join(destDir,'S'+slurmID+'__'+model_friendly_name+'.txt')
        
        with open(destFile,'w') as f:
            f.write(f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}\n')
            f.write(f'Validation set map(50-95) per category: {metrics.box.maps}\n\n\n\n')
            f.write(f'Test set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}\n')
            f.write(f'Test set map(50-95) per category: {test_metrics.box.maps}\n')
            f.write(f'Epochs: 200, Batch: {batch_size}, Resolution: {res}, Model: {model_scale}, Pretrained: {use_weights}, ColourCorrection: {colour_correction}, Channel: {channel}, Method: {method}\n')
            f.write('Model name: '+model_friendly_name)
            f.write('SlurmID: '+slurmID)
        
        
        
        # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
        # path = model.export(format="onnx")  # export the model to ONNX format
    finally:
        print('cleaning')
        os.chdir('/opt/local/data/')
        shutil.rmtree('ezam0038')
        print('done')