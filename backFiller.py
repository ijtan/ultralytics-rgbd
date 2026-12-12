import os 
from ultralytics import YOLO
import torch
from tqdm import tqdm
import gc


v8RunsPath = r'/opt/users/ezam0038/MSc/ultralytics-rgbd/YoloV8Tune'
results_dir = r'/opt/users/ezam0038/MSc/results/yolov8Tune'

if not os.path.exists(results_dir):
    os.makedirs(results_dir)

runs = os.listdir(v8RunsPath)
results = [x.split('.')[0] for x in os.listdir(results_dir)]

whiteList = ['BGR', 'A2']

results = [x for x in results if all([y in x for y in whiteList])]

resultsNoSlurm = [x.split('__')[1].split('.')[0] for x in results]
# resultsNoSlurm = [x.split('_SLRM')[0] for x in results]

print('Found existing results:', resultsNoSlurm)


for run in tqdm(runs):
    print('--> Checking run:', run, '('+str(runs.index(run)+1)+'/'+str(len(runs))+')')
    runPath = os.path.join(v8RunsPath, run)

    if run in resultsNoSlurm:
        print('Run already processed, Skipping...\n\n')
        continue
    
    if 'A2' not in run:
        print('Not A2 run, Skipping...\n\n')
        continue
    
     
    if 'BGR' not in run and 'PLAIN' not in run:
        print('Not a bgr/plain run, Skipping...\n\n')
        continue
    
    if 'fake' in run:
        print('Fake run, Skipping...\n\n')
        continue
    
    ptFile = os.path.join(runPath, 'weights', 'best.pt')
    
    if not os.path.exists(ptFile):
        print('No best.pt file found, Skipping...\n\n')
        continue
    
    print('Processing run:', run)
    # Run detection
    
    
    torchModel = torch.load(ptFile)
    print('Estimating model parameters from pt file:')
    # print('torch batch sizes, &c:', torchModel)
    

    # # Load a model
    model = YOLO(ptFile)
    
    print('YOLO Model loaded')
    
    
    
    # # using reflection to get the model properties, so we know what we can call on the model
    # al_model_properties = dir(model)
    # print(al_model_properties)
    # print(model.cfg())
    
    # params = model.parameters()
    # for p in params:
    #     print(p)
    
    # print(model.cfg)
    # # print(model.model)
    # # print(model.hyp)
    # print(model.opt)
    # print(model.device)
    # print(model.ema)
    # print(model.ema.ema)
    
    
    # exit()
    
        
    # save a txt file with the metrics under user
    destDir = '/opt/users/ezam0038/MSc/results/yolov8Tune/'
    if not os.path.exists(destDir):
        os.makedirs(destDir)
        
        
    model_friendly_name = run
    slurmID = '<unknown>'
    destFile = os.path.join(destDir,'S'+slurmID+'__'+model_friendly_name+'.txt')
    
    # create the file before running the model, so other processes can see it
    with open(destFile,'w') as f:
        f.write('Processing...')
    
   
    # Validate the model
    metrics = model.val(split='val')  # run validation on 'val'
    print(f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}')
    print(f'Validation set map(50-95) per category: {metrics.box.maps}')
    

    
    print('Testing...')
    # Test the model
    test_metrics = model.val(split='test')  # run validation on 'test'
    print(f'\n\n\n\nTest set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}')
    print(f'Test set map(50-95) per category: {test_metrics.box.maps}')

        
        
 
    batch_size = torchModel['train_args']['batch']
    res = torchModel['train_args']['imgsz']
    use_weights = torchModel['train_args']['pretrained']
    colour_correction = '-CC' in run
    model_scale = model_friendly_name
        
    
   
    channel = 'RGB'
    method = 'PLAIN'
    
    
    with open(destFile,'w') as f:
        f.write(f'Validation set Metrics: Map50: {metrics.box.map50}, Map75: {metrics.box.map75}, Map(50-95): {metrics.box.map}\n')
        f.write(f'Validation set map(50-95) per category: {metrics.box.maps}\n\n\n\n')
        f.write(f'Test set Metrics: Map50: {test_metrics.box.map50}, Map75: {test_metrics.box.map75}, Map(50-95): {test_metrics.box.map}\n')
        f.write(f'Test set map(50-95) per category: {test_metrics.box.maps}\n')
        f.write(f'Epochs: 200, Batch: {batch_size}, Resolution: {res}, Model: {model_scale}, Pretrained: {use_weights}, ColourCorrection: {colour_correction}, Channel: {channel}, Method: {method}\n')
        f.write('Model name: '+model_friendly_name)
        f.write('SlurmID: '+slurmID)
        
        
        
    # lets unload items as it is causing memory issues
    exit()