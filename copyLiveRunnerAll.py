import shutil
import cv2
import json
import os
import wandb
from ultralytics import YOLO, RTDETR, NAS
wandb.login('must', "875950208b1801d5ee0ea5b4bb56dfa8836d8f91")
import numpy as np


# build a new model from scratch
# model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--batch', type=int, help='batch size', default=8)
    parser.add_argument('--size', type=str, help='model size', default='tiny')
    parser.add_argument('--useWeights', type=bool,
                        help='use weights', default=False)
    parser.add_argument('--cc', type=bool,
                        help='colour correction', default=False)
    parser.add_argument('--resolution', type=int,
                        help='resolution', default=1024)
    parser.add_argument('--channel', type=str,
                        help='channel to use', default='BGR')
    parser.add_argument('--method', type=str,
                        help='method to use', default=None)
    parser.add_argument('--tune', type=bool, help='tune', default=False)
    parser.add_argument('--freeze', type=int, help='freeze number of layers', default=None)
    parser.add_argument('--fold', type=int, help='if for folding, specify fold id 0-(k-1)', default=None)
    parser.add_argument('--kFolds', type=int, help='if for folding, specify k', default=None)
    parser.add_argument('--multiplyChans', type=str, help='channel multiply mode', default=None, choices=['bgr', 'br', 'bg', 'gr', 'b', 'g', 'r'])
    parser.add_argument('--multiplyType', type=str, help='channel multiply type', default=None, choices=['s', 'd'])
    parser.add_argument('--threshold', type=float, help='threshold', default=None)
    parser.add_argument('--task', type=int, help='task', default=None)
    # parser.add_argument('--quantized', type=bool,
    #                     help='quantized', default=False)
    parser.add_argument('--averageMultiplyMode', type=bool,
                        help='average multiply mode', default=False)


    # v8/v9/detr
    parser.add_argument('--model', type=str, help='model', default='v8', choices=['v5',
                        'v8', 'v9', 'detr', 'nas'])

    args = parser.parse_args()

    batch_size = args.batch
    model_scale = args.size
    use_weights = args.useWeights
    colour_correction = args.cc
    res = args.resolution

    method = args.method
    channel = args.channel

    tune_model = args.tune
    
    model_type = args.model
    
    
    foldId = args.fold
    kFolds = args.kFolds
    
    channelMultiplyChans = args.multiplyChans
    channelMultiplyType = args.multiplyType
    
    mapThreshold = args.threshold
    
    taskOverride = args.task
    
    avgMultiplyMode = args.averageMultiplyMode

    
    
    fullModel = ''
    
    freeze = args.freeze
    
    if (freeze is not None and freeze) and not use_weights:
        raise ValueError('Freeze requires pretrained weights')
    
    
    if 's' in channel.lower() and method is None:
        raise ValueError('Method must be specified for saliency channel')
    
    if model_type == 'v8':
        if model_scale not in ['n', 's', 'm', 'l', 'x']:
            raise ValueError('Invalid model scale')
        
        fullModel = f'yolov8{model_scale}'
        
    elif model_type == 'v5':
        if model_scale not in ['n', 's', 'm', 'l', 'x']:
            raise ValueError('Invalid model scale')
        
        fullModel = f'yolov5{model_scale}'
       
        
    elif model_type == 'v9':
        if model_scale not in ['c','e']:
            raise ValueError('Invalid model scale')
    
        fullModel = f'yolov9{model_scale}'
    
    elif model_type == 'detr':
        if model_scale not in ['l', 'x','resnet50','resnet101']:
            raise ValueError('Invalid model scale')

        fullModel = f'rtdetr-{model_scale}'
        
    elif model_type == 'nas':
        if model_scale not in ['s', 'm', 'l']:
            raise ValueError('Invalid model scale')
        fullModel = f'yolo_nas_{model_scale}'
        
    else:
        raise ValueError('Invalid model type')

    if use_weights and len(channel) == 3:
            fullModel += '.pt'
    else:
        fullModel += '.yaml' 
        
    if channelMultiplyChans is not None and channelMultiplyType is None or channelMultiplyChans is None and channelMultiplyType is not None:
        raise ValueError('Both channel multiply chans and type must be specified')
    
    if channelMultiplyChans is not None:
        for c in channelMultiplyChans:
            if c not in 'bgr': 
                raise ValueError('Invalid channel multiply channel')
            
            if c not in channel.lower():
                raise ValueError('Channel multiply channel not in channel')
            
            
        if channelMultiplyType not in ['s', 'd']:
            raise ValueError('Invalid channel multiply type')
    
    

    foldMode = False
    # fold validations
    if (foldId and kFolds is None) or (kFolds and foldId is None):
        raise ValueError('Both fold and kfolds must be specified')

    if foldId is not None and kFolds is not None:
        foldMode = True
        
        
    if foldMode:
        if foldId >= kFolds:
            raise ValueError('Fold id must be less than kFolds')
        
    folds_paths = '/opt/users/ezam0038/MSc/data/amphora/folds/'
    # example = folds_paths + jsonFolds3flat.json where 3 is the number of kfolds
    
    # {
    # "TKD00610": [
    #     "train",
    #     "train",
    #     "test"
    # ],
    
    fold_map = None
    
    if foldMode:
        foldMapPath = folds_paths + f'jsonFolds{kFolds}flat.json'
        if not os.path.exists(foldMapPath):
            raise ValueError(f'Fold map not found: {foldMapPath}')
        
        allFolds = json.load(open(foldMapPath))
        
        fold_map = {}
        
        for image in allFolds:
            fold_map[image] = allFolds[image][foldId]
            
        # this will leave us with a map of image: set, where set is train, or test
        # for val, we will use the test set
        



    # quantized = args.quantized
    quantized = False

    # originalTrainImageLocation = r'opt/users/ezam0038/MSc/data/amphora/yolo-rescaled/train/images'
    originaDataLocation = r'/opt/users/ezam0038/MSc/data/amphora/yolo-rescaled/'

    # if quantized and colour_correction:
    #     raise ValueError(
    #         'Quantized and colour correction are mutually exclusive as of now')

    if colour_correction:
        originaDataLocation = originaDataLocation.replace(
            'yolo-rescaled', 'yolo-rescaled-cc')

    # if quantized:
    #     originaDataLocation = originaDataLocation.replace(
    #         'yolo-rescaled', 'yolo-rescaled-quanta')

    # copy the original dataset to the local machine
    newParent = r'/opt/local/data/ezam0038/amphora/yolo-rescaled-map/'
    if os.path.exists(newParent):
        shutil.rmtree(newParent)

    # lock the parent folder to prevent access by other users - aaand this only locks write end execs woops
    os.makedirs(newParent)
    os.chmod(newParent, 0o700)
    # copy the original data to the new location
    shutil.copytree(originaDataLocation, newParent, dirs_exist_ok=True)

    # delete any .cache files
    from pathlib import Path
    for path in Path(newParent).rglob('*.cache'):
        print('Deleting:', path)
        os.remove(path)


    allImages = []
    sets = ['train', 'val', 'test']
    for s in sets:
        allImages += os.listdir(os.path.join(newParent, s, 'images'))

    print('Got all images:', len(allImages))

    # if needed, these are populated to map ImageName: depthMapLocation, which will be a grayscale map, that we will fit into the original images according to the channel configuration
    # example if BGS, then we will fit the saliency map into the Red channel of the BGR image
    # or if BGRS, then we will fit the saliency as an alpha channel, and the depth map, as an additional channel

    # if len(channel) > 3:
    #     raise ValueError('4+ channels are not yet implemented')
    # N_CHANNELS = os.environ.get('ULTRALYTICS_TRAINING_CHANNELS', 3)   # RGB images

    # set the environment variable to the number of channels
    os.environ['ULTRALYTICS_TRAINING_CHANNELS'] = str(len(channel))
    
    print('Num channels is:', os.environ['ULTRALYTICS_TRAINING_CHANNELS'])
    
    saliencyMapLocation = None
    depthMapLocation = None
    
    if 's' in channel.lower() or (channelMultiplyChans is not None and 's' in channelMultiplyType):
        saliencyMapLocation = '/opt/users/ezam0038/MSc/data/amphora/maps/saliency/'+method
        
    if 'd' in channel.lower() or (channelMultiplyChans is not None and 'd' in channelMultiplyType):
        depthMapLocation = '/opt/users/ezam0038/MSc/data/amphora/maps/depth'

    salmaps = {}
    depthmaps = {}

    if 's' in channel.lower():

        if method is None:
            raise ValueError('Method must be specified for saliency channel')
        

        if not os.path.exists(saliencyMapLocation):
            raise ValueError(
                f'Method {method} not found in saliency map location: {saliencyMapLocation}')

        maps = os.listdir(saliencyMapLocation)

        mapNamesOnlly = [m.split('.')[0] for m in maps]
        imagesNamesOnly = [i.split('.')[0] for i in allImages]

        missingMaps = [i for i in imagesNamesOnly if i not in mapNamesOnlly]
        if len(missingMaps) > 0:
            raise ValueError(
                f'Missing Saliency maps for the following images: {missingMaps}')


    if 'd' in channel.lower():


        if not os.path.exists(depthMapLocation):
            raise ValueError(
                f'Depth map location not found: {depthMapLocation}')

        depthMaps = os.listdir(depthMapLocation)

        depthMapNamesOnlly = [m.split('.')[0] for m in depthMaps]
        imagesNamesOnly = [i.split('.')[0] for i in allImages]

        missingMaps = [
            i for i in imagesNamesOnly if i not in depthMapNamesOnlly]
        if len(missingMaps) > 0:
            raise ValueError(
                f'Missing Depth maps for the following images: {missingMaps}')

    # create the new dataset
    # for each image, we will create a new image, with the saliency map fitted into the specified channel
    trainlist = os.listdir(os.path.join(newParent, 'train', 'images'))
    vallist = os.listdir(os.path.join(newParent, 'val', 'images'))
    testlist = os.listdir(os.path.join(newParent, 'test', 'images'))
    
    
    # also remove any .txt annotation files
    for path in Path(newParent).rglob('*.txt'):
        os.remove(path)

    
    
    
    for list, name in zip([trainlist, vallist, testlist], ['train', 'val', 'test']):
        for newImage in list:
            #    we will be overwriting the original images, which is why we copied the original dataset to a new location
            # extract only the name of the image
            newImageName = newImage.split('.')[0]
            
          
            

            # load the original image
            imgLoc = os.path.join(newParent, name, 'images', newImage)
            # print('Loading:',imgLoc)

            img = cv2.imread(imgLoc).astype(np.float32)
            # format is currently BGR

            B, G, R = cv2.split(img)

            S = None
            if 's' in channel.lower() or (channelMultiplyChans is not None and 's' in channelMultiplyType):
                salName = newImageName+'.png'

                S = cv2.imread(os.path.join(saliencyMapLocation,salName), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                

                    

                # we may have to upscale the saliency map to fit the original image
                if S.shape != B.shape:
                    S = cv2.resize(
                        S, (B.shape[1], B.shape[0]), interpolation=cv2.INTER_CUBIC)
                    
                    
                if mapThreshold is not None:
                    S[S < mapThreshold] = 0
                    S[S >= mapThreshold] = 255

            if 'd' in channel.lower() or (channelMultiplyChans is not None and 'd' in channelMultiplyType):
                depthName = newImageName+'.png'

                D = cv2.imread(os.path.join(depthMapLocation,
                               depthName), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                
                
                
                if D.shape != B.shape:
                    D = cv2.resize(
                        D, (B.shape[1], B.shape[0]), interpolation=cv2.INTER_CUBIC)
                    
                    
                if mapThreshold is not None:
                    D[D < mapThreshold] = 0
                    D[D >= mapThreshold] = 255

            img_chans = []
            # start creating new image
            # FLIP B and R because we are using BGR
            for c in channel.lower():
                
                chan = None
                
                if c == 'b':
                    chan = B
                elif c == 'g':
                    chan = G
                elif c == 'r':
                    chan = R
                elif c == 's':
                    chan = S
                elif c == 'd':
                    chan = D
                    
                    
                # should we multiply the channel by some map ? 
                if channelMultiplyChans is not None and c in 'bgr' and (c in channelMultiplyChans):
                    salMode = channelMultiplyType == 's'
                    
                    mapToUse = S if salMode else D
                
                    
                    chan = chan.astype(np.float32)
                    
                    if avgMultiplyMode:
                        # instead of multiply - we need to take the average
                        added = np.add(chan, mapToUse)
                        chanMult = np.divide(added, 2)
                        
                        # make sure still within bounds
                        chanMult[chanMult > 255] = 255
                        chanMult[chanMult < 0] = 0

                    else:
                        mapToUse /= 255
                        chanMult = np.multiply(chan, mapToUse)
                    
                    chan = chanMult
                    
                img_chans.append(chan)
                    

            newImg = cv2.merge(img_chans)
            newImg = newImg.astype(np.uint8)
            
            setDir = name
            
            # before saving, we will check if we are folding
            if fold_map is not None:
                imgNoExt = newImage.split('.')[0]
                
                if imgNoExt not in fold_map:
                    raise ValueError(f'Image {imgNoExt} not found in fold map')
                
                setDir = fold_map[imgNoExt]

            # save the new image
              # force the image to be a png if we have 4 channels
            if len(channel) > 3:
                newImage = newImageName + '.png'
                # remove the jpg file
                os.remove(imgLoc)
                
            cv2.imwrite(os.path.join(newParent, setDir,'images', newImage), newImg)
            
            if setDir != name and os.path.exists(imgLoc):
                # print('Copied:', newImage, 'to:', setDir, 'from:', name)
                # delete the original image
                os.remove(imgLoc)
            
            # and, since we have the path, also copy the annotation file
            annDir = os.path.join(newParent, name, 'labels')
            annFile = newImage.split('.')[0] + '.txt'
            oldAnnPath = os.path.join(originaDataLocation, name, 'labels', annFile)
            newAnnPath = os.path.join(newParent, setDir, 'labels', annFile)
            
            shutil.copy(oldAnnPath, newAnnPath)

    # to ensure data was copied correctly, we will check the number of images in the new dataset
    trainlistImagesNew = os.listdir(os.path.join(newParent, 'train', 'images'))
    vallistImagesNew = os.listdir(os.path.join(newParent, 'val', 'images'))
    testlistImagesNew = os.listdir(os.path.join(newParent, 'test', 'images'))
    
    trainlistLabelsNew = os.listdir(os.path.join(newParent, 'train', 'labels'))
    vallistLabelsNew = os.listdir(os.path.join(newParent, 'val', 'labels'))
    testlistLabelsNew = os.listdir(os.path.join(newParent, 'test', 'labels'))
    
    print('Train images:', len(trainlistImagesNew), 'Labels:', len(trainlistLabelsNew))
    print('Val images:', len(vallistImagesNew), 'Labels:', len(vallistLabelsNew))
    print('Test images:', len(testlistImagesNew), 'Labels:', len(testlistLabelsNew))
    
    # also ensure no overlap between the sets
    trainSet = set(trainlistImagesNew)
    valSet = set(vallistImagesNew)
    testSet = set(testlistImagesNew)
    
    if len(trainSet.intersection(testSet)) > 0:
        raise ValueError('Train and Test sets have overlapping images')
    
    if len(trainSet.intersection(valSet)) > 0:
        raise ValueError('Train and Val sets have overlapping images')
    
    if len(valSet.intersection(testSet)) > 0 and not (foldMode):
        raise ValueError('Val and Test sets have overlapping images')
            

    print('Got use weights option:', use_weights)

    slurmID = os.environ['SLURM_JOB_ID']
    slurmID = 'local' if slurmID is None else slurmID

    try:
        weightExtension = 'pretrained'
        if not use_weights:
            weightExtension = 'noWeights'

        data_file = '/opt/users/ezam0038/MSc/ultralytics-rgbd/ultralytics/cfg/datasets/AmphoraCustomLive'
        
        if (foldMode):
            data_file += 'NoVal'
        
        ccExtension = '-CC' if colour_correction else ''
        qunatizedExtension = '-Quantized' if quantized else ''
        freezeExtension = f'-Freeze{freeze}' if freeze is not None else ''
        
        arraySlurmId = os.environ['SLURM_ARRAY_JOB_ID'] if 'SLURM_ARRAY_JOB_ID' in os.environ else None
        
        arraySlurmId = taskOverride if taskOverride is not None else arraySlurmId
        foldTaskExtension = f'task{arraySlurmId}_' if arraySlurmId is not None else ''
        
        foldExtension = f'_Fold{foldId}of{kFolds}_{foldTaskExtension}' if (foldMode) else ''
        
        saliencyMultiplyExtension = f'-ChanMultiply_{channelMultiplyChans}_{channelMultiplyType}-' if channelMultiplyChans is not None else ''
        saliencyMultiplyExtension += f'AvgMultiply-' if avgMultiplyMode and channelMultiplyChans is not None else ''

        
        thresholdExtension = f'-Threshold{mapThreshold}' if mapThreshold is not None else ''

        methodName = method if method is not None else ''
        model_friendly_name = f"A2-{channel}-{methodName}-{model_type}-NotAugmented-res{res}x-{model_scale}-{weightExtension}{ccExtension}{qunatizedExtension}{freezeExtension}{foldExtension}{saliencyMultiplyExtension}{thresholdExtension}_SLRM{slurmID}_"

        # Load a model
        print('Loading model: ', fullModel)
        mode  = None
        if model_type == 'detr':
            model = RTDETR(fullModel)
        elif model_type == 'nas':
            model = NAS(fullModel)
        else:
            model = YOLO(fullModel)
            
        if len(channel) == 3 and use_weights:
            weights = fullModel.replace('.yaml','.pt')
            model = model.load(weights)
            
        # Use the model
        projName ='UltralyticsAll-Fixed' if not (foldMode) else 'UltralyticsAllFold-Fixed'
        
        oldRuns = None
        if os.path.exists(projName) and os.path.isdir(projName):
            oldRuns = os.listdir(projName)
            print(f'Found {len(oldRuns)} old runs')


        if not tune_model:

            model.train(
                data=data_file+'.yaml',
                epochs=250,
                imgsz=res,
                resume=False,
                batch=batch_size,  # train 300 epochs
                name=model_friendly_name,
                augment=False,
                pretrained=use_weights,
                project=projName,
                freeze=freeze
            )

        else:
            raise ValueError('Tune mode not supported')
             # update the model name generator for tune 
             
            # print('----TUNE MODE----')
            # model_friendly_name = f"A2-{channel}-{methodName}TUNE-{model_type}-AlbumAugmented-res{res}x-{model_scale}-{weightExtension}{ccExtension}{qunatizedExtension}{freezeExtension}_SLRM{slurmID}_"
            # model.load()
            # model.tune(data=data_file+'.yaml',
            #             epochs=300,
            #             iterations=100,
            #             imgsz=res,
            #             optimizer='AdamW',
            #            batch=batch_size,  # train 300 epochs
            #             name=model_friendly_name,
            #             # augment=False,
            #             # pretrained=use_weights,
            #             project='UltralyticsTune2' if not (foldMode) else 'UltralyticsTune2Fold',
            # )
                
                
        model = None
        
        # load the best model, instead of latest
        # we dont have any real ways of doing this, so we will load all runs which have the model name, then remove the old ones that also had the namem, and then get the latest one 
        
        newRuns = os.listdir(projName)
        newRuns = [r for r in newRuns if model_friendly_name in r]
        if oldRuns is not None:
            newRuns = [r for r in newRuns if r not in oldRuns]
        newRunsByTime = sorted(newRuns, key=lambda x: os.path.getmtime(os.path.join(projName, x)))
        latestRun = newRunsByTime[-1]
        
        
        bestsPath = os.path.join(projName, latestRun, 'weights', 'best.pt')
        print('Loading best model:', bestsPath)
        model = YOLO(bestsPath)

        print('='*50)
        print('Training complete')
        print('='*50)
        print('Validating...')
        # Validate the model
        metrics = model.val(split='val')  # run validation on 'val'
        print(
            f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}')
        print(f'Validation set map(50-95) per category: {metrics.box.maps}')

        print('Testing...')
        # Test the model
        test_metrics = model.val(split='test')  # run validation on 'test'
        print(
            f'\n\n\n\nTest set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}')
        print(f'Test set map(50-95) per category: {test_metrics.box.maps}')

        # save a txt file with the metrics under user
        destDir = '/opt/users/ezam0038/MSc/results/yolov8Quant/'

        if not quantized:
            destDir = destDir.replace('yolov8Quant', 'alltralytics-fixed')
            
        if tune_model:
            destDir += '-tune'

        if not os.path.exists(destDir):
            os.makedirs(destDir)

        destFile = os.path.join(destDir, 'S'+slurmID +
                                '__'+model_friendly_name+'.txt')

        with open(destFile, 'w') as f:
            f.write(
                f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}\n')
            f.write(
                f'Validation set map(50-95) per category: {metrics.box.maps}\n\n\n\n')
            f.write(
                f'Test set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}\n')
            f.write(
                f'Test set map(50-95) per category: {test_metrics.box.maps}\n')
            f.write(
                f'Epochs: 250, Batch: {batch_size}, Resolution: {res}, Model: {model_scale}, Pretrained: {use_weights}, ColourCorrection: {colour_correction}, Channel: {channel}, Method: {method}\n')
            f.write('Model name: '+model_friendly_name)
            f.write('SlurmID: '+slurmID)

        # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
        # path = model.export(format="onnx")  # export the model to ONNX format
    finally:
        print('cleaning')
        os.chdir('/opt/local/data/ezam0038')
        # shutil.rmtree('ezam0038')
        # excludeList = ['.conda']
        excludeList = []
        filesAndFolders = os.listdir()
        for f in filesAndFolders:
            if f not in excludeList:
                print('Deleting:', f)
                shutil.rmtree(f)
        print('done')
