# Hand Pose Estimation Lab Analysis

### 1. Hardware Profiling & Resource Metrics
* Allocated Target Computing Device: 
  - For the 50 Epoch run, a T100 GPU was used. For the 100 Epoch run, a T4 x2 GPU was used.
* Configured Execution Batch Size: The batch size was 16 for both runs
* Absolute Processing Duration Spent Per Epoch: For the baseline run it took 10 minutes 19 seconds per epoch. For the Advanced run it took 6 minutes 47 seconds per epoch. The difference is likely due to the fact that the advanced was run in parallel T4. 

### 2. Performance Tracking Metrics Ledger (Best Validated Checkpoint)
* Overall Training Budget Epochs Completed: In both cases the full set of planned epochs was completed. 50 for the baseline and 100 for the advanced. 
* Box Loss (box_loss): Baseline: 0.499 , Advanced: 0.404
* Pose Loss (pose_loss): Baseline: 1.166 , Advanced: 2.211
* Class Loss (cls_loss): Baseline: 0.180 , Advanced: 0.228
* Tracking Precision Score (Pose mAP50): Baseline: 0.902, Advanced: 0.876
* Rigorous Generalization Bound Score (Pose mAP50-95): Baseline: 0.764 , Advanced: 0.728

### 3. Optimization and Loss Landscape Analysis
*Paste or embed an image snapshot of your custom Train Loss vs. Validation Loss curves from your Weights & Biases cloud dashboard here.*

![alt text](images/pose_loss.png)

![alt text](images/box_loss.png)

![alt text](images/class_loss.png)

* **Critical Evaluation Reflection**: 

Identify the precise epoch index where your validation loss curve hit its minimum inflection point before stabilizing or rebounding. Explain whether your model ran to your full allocated epoch limit or tripped your early stopping patience threshold. Discuss how your custom optimization changes (e.g., adaptive optimizers, cosine learning curves, and loss weightings) influenced real-world joint tracking accuracy compared to the baseline run.

While improvement continued through the end of the full epoch allotment (100), most of the improvemnt was done by epoch 90. The model did not run at the patience threshold. 
The optimizations did not appear to help, in fact they resulted in inferior performance to the baseline trial