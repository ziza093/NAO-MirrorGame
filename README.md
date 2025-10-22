Project title: Mirror Game with NAO


| Nr.  | Autor(i) / An | Titlul articolului / proiectului | Aplicatie / Domeniu | Tehnologii utilizate | Metodologie / Abordare | Rezultate | Limitari | Comentarii suplimentare |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1  | Sayantan Chatterjee, Faheem H. Zunjani, Souvik Sen, Gora C. Nandi | Real-Time Object Detection and Recognition on Low-Compute Humanoid Robots using Deep Learning | Computer Vision and Pattern Recognition | NAO Robots, YOLO detection network v3 | Modifying YOLO for use-case of the robot to work faster on the lower resolution images with minimal loss of overall accuracy and connecting the robot to a pipeline to improve the frame-per-second of the resultant output stream | A real-time detection and recognition of multiple objects in the robot's field of view | Extremely limited compute capabilities of the NAO robot(poor quality of the input) | The use of the same equipment, such as NAO Robot, provides us with a better understanding of how to use it properly, by recommending a better technology(YOLOv3) which can be modified to our liking towards our project. |
| 2  | SIFAN JIANG / december 18, 2020 | Re-target Human Gesticulation to a Humanoid Robot NAO | In this
thesis work, we developed an automatic system taking human motion capture data as input and output the joint angle sequence for the humanoid robot NAO that mimics the human motion. |  | Trained a Multilayer Perceptron (MLP) model to map human poses to NAO’s poses frame by frame.
Afterwards, we used constrained optimization
and smoothing to make the motion fit the physical limitations of NAO and be
smooth. | When training the MLP model, we randomly searched the hyper-parameters
of the model to increase the prediction performance. After random search, we ablated some hyper-parameters and preprocesses, like weight decay, dropout rate, and PCA, to check whether they were useful to improve the prediction ability. We found applying PCA on human poses to reduce the input dimensions would not decrease the error on the
test data, while weight decay and dropout could decrease the error (the deduction was not obvious because the weight decay and the dropout rate obtained from the random search were small). | (*)Two similar human poses could have distinct corresponding NAO poses since the similarity between one NAO pose and one human pose was
decided intuitively. Also, for the same human poses, our focus may be different. For example, we might focus on the relative position of the
hands to the body at the first, while the focus might be put on the elbow angles for the next time. The different focus then cause the different NAO poses; (*)Two distinct human poses could be mimicked by two similar NAO poses
for the similar reason with the previous problem. |  |
| 3  | Yifei Liu | Vision-Based Robotic Dance Motion Capture System | Computer Vision, Machine Learning and Robotic Control Technologies | NOA Robot, NVIDIA Jetson AGX Xavier module, OpenCV | This system cleverly combines multi-view computer vision technology and humanoid robot control, using six high-speed cameras and an improved posture estimation algorithm to achieve high-precision human motion capture. | Experimental tests show that NAO can replicate basic human dancer movements, such as turning and jumping, with 95% accuracy. | Temporal consistency constraints, using information from previous and subsequent frames to enhance detection stability. | Having the same subject, mimicking human movements, provides us with a start-up on the code (including an example) and on understanding the needs of the robot. |
| 4  | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla  |
| 5  | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla | bla bla  |


------LINKS------
1: https://arxiv.org/pdf/2002.03735
2: https://www.diva-portal.org/smash/get/diva2:1524432/FULLTEXT01.pdf
3: https://ieeexplore.ieee.org/abstract/document/10761905
