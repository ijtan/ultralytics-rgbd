 
from ultralytics import YOLO
import os
from datetime import datetime

if __name__ == '__main__':
    # model = YOLO('yolov8.yaml')
    model = YOLO('VD8/train20/weights/last.pt')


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
    destDir = 'results/alltralytics'
    slurmID = 'LOCAL'
    model_friendly_name = 'yolovd8-'+datetime.now().strftime("%Y%m%d-%H%M%S")+'-AmphoraRGBDNoCc-250epochs-batch2-imgsz1024-sizeM'
    batch_size = 2
    res = 1024
    model_scale = 'm'
    use_weights = False
    colour_correction = False
    channel = 'BGRD'
    method = 'yolovd8'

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
            f'Epochs: 200, Batch: {batch_size}, Resolution: {res}, Model: {model_scale}, Pretrained: {use_weights}, ColourCorrection: {colour_correction}, Channel: {channel}, Method: {method}\n')
        f.write('Model name: '+model_friendly_name)
        f.write('SlurmID: '+slurmID)