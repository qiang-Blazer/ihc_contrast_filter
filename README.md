## ihc_qc_contrast_filter 
This is the code for filtering contrast part in the IHC image

### Prerequisites
```bash
pip install -r requirements.txt
```

### Usage
You can directly use the checkpoints in ``checkpoints`` folder to conduct the filteration. 

#### First predict the results using pred.py
You need to clear the ``Dataset/no_labeled_data`` directory and put your IHC images to be filered in ``Dataset/no_labeled/images`` directory. Then run the following command:
```bash
python pred.py
```
You can modify the arguments used in the ``pred.py`` file. 

If with default arguments, this will produce ``Dataset/no_labeled_data/pred_masks`` directory containing 3 types of predicted masks named ``384``, ``512`` and ``intersection``. 

This will also produce ``Dataset/no_labeled_data/visualization`` directory containing the visualization of the 3 predicted masks in one figure and ``Dataset/no_labeled_data/dice_scores.txt`` file containing the dice score of the predicted mask in ``384`` and ``512``.

All the predicted mask files and visualization files have the same name with the file in ``Dataset/no_labeled_data/images`` directory.

#### Then filter the images using filter_interactive.ipynb
You need to clear the ``Dataset/train_data_new`` directory and change the arguments in the front of the ``filter_interactive.ipynb`` file if you have modified the arguments when running the ``pred.py`` file. 

The arguments in the ``filter_interactive.ipynb`` are:

- filtered_data_dir = "Dataset/train_data_new"  ，Directory containing the filtered data (can be used to train)
- to_filter_data_dir = "Dataset/no_labeled_data"  ， Directory containing the data to filter
- visualization_dir = "Dataset/no_labeled_data/visualization"  ，Directory containing visualization plots
- filter_threshold = 0.8 ，Dice threshold for filtering
    
You can change the filter_threshold to adjust the threshold for filtering. Then run jupyer cell in the ``filter_interactive.ipynb`` file. 

This will first filter the images and masks with dice score higher than the threshold and then give you an interactive interface to manually filter the images and masks with dice score lower than the threshold.

This filtered results will be in ``Dataset/train_data_new`` directory containing the filtered images and masks.

#### Optional: Train your own model or train with filtered data
If you want to train your own model, you can use the following command:
```bash
python train.py
```
You can modify the arguments used in the ``train.py`` file. 

Key arguments need your attention: 

``--data_dir`` with default value ``Dataset/train_data``, you need to put the images and masks used to train the model to the ``Dataset/train_data``. If you want to use the filtered data, you can change it to ``Dataset/train_data_new`` or move the filtered files in ``Dataset/train_data_new`` to ``Dataset/train_data`` to add the data to train (you can do the loop to get a more robust model gradually).

``--result_dir`` with default value ``runs/0``, this is the directory to save the trained model and the arguments. If you want to filter with your trained model, you need to replace the checkpoint in the ``checkpoint`` directory with the the trained model checkpoint in the ``--result_dir`` oriented directory.
