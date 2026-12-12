from ultralytics import YOLO
import wandb
import os
wandb.login('must',"875950208b1801d5ee0ea5b4bb56dfa8836d8f91")

ittiZipped = 'https://drive.google.com/file/d/1xCtjqfJPnisql9P8N4BLEv5gt0uvLzHE/view?usp=sharing'

# import gdown
import shutil


# build a new model from scratch
# model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
if __name__ == "__main__":



    # method = 'deepgaze'
    # channel = 'BGRS'
    # batch_size = 12

    #parse args: python3 cloneAndRun.py --channel BGRS --method itti --batch 12
    import argparse
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--channel', type=str, help='channel to use', default='BGR')
    parser.add_argument('--method', type=str, help='method to use', default='itti')
    parser.add_argument('--batch', type=int, help='batch size', default=8)
    parser.add_argument('--scale', type=str, help='model scale', default='n')

    args = parser.parse_args()

    channel = args.channel
    method = args.method
    batch_size = args.batch
    model_scale = args.scale


    

    # download folder using drive
    # gdrive.download_folder(gdriveFolder, 'gdriveFolder')


    # from googledriver import download as gdriveDownload

    # gdriveDownload(ittiZipped, None, '/opt/local/data/ezam0038/itti.zip')
    # gdown.download('https://drive.google.com/file/d/1xCtjqfJPnisql9P8N4BLEv5gt0uvLzHE/view?usp=sharing','/opt/local/data/ezam0038/',fuzzy=True)
   

    

    # url = 'https://drive.google.com/uc?id='+driveFolderId
    # output = '/opt/local/data/ezam0038/saliencyMerged.tgz'
    # gdown.download(url, output, quiet=False)

    driveDicts = {
        'itti': 'https://drive.google.com/file/d/1xCtjqfJPnisql9P8N4BLEv5gt0uvLzHE',
        'deepgaze': 'https://drive.google.com/file/d/1-13UYIBPX7C51z-akPnUpL8J1Tg1c8dn',
        'emlnet': 'https://drive.google.com/file/d/1-0-Bvz1TG5FAFrXlMqFExhhvSQvzLHlg'
    }

    driveLinkZip = driveDicts[method]

    

    methodZippedPath = f'/opt/local/data/ezam0038/{method}.zip'
    if os.path.exists(methodZippedPath):
        print('content exists, skipping download and unzip')
    else:
        ogDir = os.getcwd()
        os.chdir('/opt/local/data/ezam0038/')
        print('Downloading...')
        # print(f"[]gdown '{driveLinkZip}' --fuzzy --continue")
        # os.system(f"gdown '{driveLinkZip}' --fuzzy --continue")

        # google download v90019210972
        #!/bin/bash
# fileid="1-0-Bvz1TG5FAFrXlMqFExhhvSQvzLHlg"
# filename="plsAhdem.zip"
# html=`curl -c ./cookie -s -L "https://drive.google.com/uc?export=download&id=${fileid}"`
# curl -Lb ./cookie "https://drive.google.com/uc?export=download&`echo ${html}|grep -Po '(confirm=[a-zA-Z0-9\-_]+)'`&id=${fileid}" -o ${filename}

        fileId = driveLinkZip.split('/d/')[1]
        fileId = fileId.split('/')[0]
        print('fileId: ', fileId)
        fileName = f"{method}.zip"

        # run the curl command
        html = os.system(f"curl -c ./cookie -s -L 'https://drive.google.com/uc?export=download&id={fileId}'")
        # print('html: ', html)
        print('Starting download...', flush=True)
        # os.system(f"curl -Lb ./cookie 'https://drive.google.com/uc?export=download&`echo {html}|grep -Po '(confirm=[a-zA-Z0-9\-_]+)'`&id={fileId}' -o {fileName}")

        bashFile = f"~/MSc/gdriveDownloader.sh {fileId} {fileName}"
        os.system(f"bash {bashFile}")

        


        print('Done downloading...')
        os.system(f'unzip {method}.zip')
        print('Done unzipping...')
        os.chdir(ogDir)

    print('starting model- now dir is: ', os.getcwd())

    # create a custom YAML

    referenceYAML = "AmphoraSaliencyIttiBGS.yaml"
    outputCustomYaml = f"AmphoraSaliency-{method}{channel}.yaml"
    with open(referenceYAML, 'r') as file:
        filedata = file.read()
        filedata = filedata.replace('itti', method)
        filedata = filedata.replace('BGS', channel)
        

        # save the file
        with open(outputCustomYaml, 'w') as file:
            file.write(filedata)



    try:

        

        # Load a model
        model = YOLO(f"yolov8{model_scale}-rgbd.yaml")
        # Use the model
        res = 1024
        
        model.train(
            data=outputCustomYaml,
            epochs=300,
            imgsz=res,
            resume=False,
            batch=batch_size,  # train 300 epochs
            name=f"{channel}-{method}-RealNoAugments-NoCC-{res}_batch{batch_size}_scale{model_scale.upper()}_uni__",
            augment=False,
        )
        metrics = model.val()  # evaluate model performance on the validation set
        # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
        path = model.export(format="onnx")  # export the model to ONNX format
    finally:
        # print('cleaning')
        # os.chdir('/opt/local/data/')
        # shutil.rmtree('ezam0038')
        print('done')