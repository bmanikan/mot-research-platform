# Motion-Only Multi-Object Tracking: Curated Resource List

Last updated: 2026-04-07

---

## YouTube Videos and Video Lectures

### Kalman Filter Tutorials

| Title | Channel / Source | URL | Notes |
|-------|-----------------|-----|-------|
| Special Topics - The Kalman Filter (55 video series) | Michel van Biezen / iLectureOnline | http://www.ilectureonline.com/lectures/subject/SPECIAL%20TOPICS/26/190 | Comprehensive 55-part series covering Kalman filter from basics to advanced. Covers flowcharts, Kalman gain, state estimation, and matrix formulations. One of the most thorough free video courses available. |
| Introduction to Kalman Filters for Object Tracking | MathWorks | https://www.mathworks.com/videos/introduction-to-kalman-filters-for-object-tracking-79674.html | Shows how to use configureKalmanFilter and vision.KalmanFilter to track moving objects in video. Handles inaccurate/missing detections. MATLAB-focused. |
| Object Tracking Lecture Series | University of Amsterdam (Arnold Smeulders) | https://www.classcentral.com/course/youtube-object-tracking-132183 | University-level lecture on tracking challenges and algorithms including Normalized Cross-Correlation, Lucas Kanade, Mean Shift, and incremental visual tracking. |

### Multi-Object Tracking Explained

| Title | Channel / Source | URL | Notes |
|-------|-----------------|-----|-------|
| Multi-Object Tracking with Ultralytics YOLO26 (BoT-SORT & ByteTrack) | Ultralytics | https://youtu.be/qQkzKISt5GE | Tutorial covering built-in BoT-SORT and ByteTrack in YOLO26. Shows track vs predict mode and real-time tracking on video. |

---

## Blog Posts and Tutorials

### Kalman Filter Fundamentals

| Resource | URL | Quality | What It Covers |
|----------|-----|---------|----------------|
| How a Kalman Filter Works, in Pictures (Bzarg) | https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/ | 5/5 | The best visual introduction to Kalman filters. Uses pictures and intuition to explain state estimation, prediction, and update steps before diving into math. Uses a robot GPS tracking example. Widely cited. |
| Kalman Filter Explained Through Examples | https://kalmanfilter.net/ | 5/5 | Step-by-step numerical examples from 1D to multi-dimensional. Walks through the full derivation of Kalman filter equations. Excellent for building computational intuition. |
| Understanding Kalman Filters with Python (Medium) | https://medium.com/@jaems33/understanding-kalman-filters-with-python-2310e87b8f48 | 4/5 | Describes KF as a uni-modal recursive estimator. Python code examples. Good bridge between theory and implementation. |
| What I Was Missing While Using The Kalman Filter for Object Tracking (TDS) | https://towardsdatascience.com/what-i-was-missing-while-using-the-kalman-filter-for-object-tracking-8e4c29f6b795/ | 4/5 | Practical pitfalls and gotchas when applying Kalman filters to tracking. Covers predict and update steps with emphasis on common mistakes. |
| Mahalanobis Distance Usage in Machine Learning (Medium) | https://dilipkumar.medium.com/mahalanobis-distance-usage-in-machine-learning-2bd4bcacbcd2 | 3/5 | Explains Mahalanobis distance concept and its role in accounting for covariance structure. Relevant to understanding UCMCTrack's MMD metric. |
| Mahalanobis Distance with Python Examples | https://machinelearningplus.com/statistics/mahalanobis-distance/ | 4/5 | Practical tutorial with Python code. Explains how Mahalanobis distance measures distance from the mean considering the shape of the data (covariance). |

### Kalman Filter Implementation Tutorials

| Resource | URL | Quality | What It Covers |
|----------|-----|---------|----------------|
| Object Tracking: Simple Implementation of Kalman Filter in Python | https://machinelearningspace.com/object-tracking-python/ | 4/5 | 1D object tracking with KF in Python. Good starting point for implementation. |
| 2-D Object Tracking using Kalman Filter in Python | https://machinelearningspace.com/2d-object-tracking-using-kalman-filter/ | 4/5 | Extends to 2D tracking. Covers state vectors for position and velocity in both axes. |
| Kalman Filter - Predict Trajectory of an Object (Pysource) | https://pysource.com/2021/11/02/kalman-filter-predict-the-trajectory-of-an-object/ | 3/5 | Simple OpenCV-based implementation. Good for quick prototyping. |
| Kalman Filter OpenCV Python Example (Pierian Training) | https://pieriantraining.com/kalman-filter-opencv-python-example/ | 3/5 | Sets up state vectors and transition matrices for tracking. Shows the full matrix setup process. |
| OpenCV Kalman Filter Comprehensive Guide | https://www.bacancytechnology.com/qanda/python/opencv-kalman-filter-with-python | 3/5 | Comprehensive walkthrough of OpenCV's Kalman filter API with Python. |

### MOT Algorithm Tutorials

| Resource | URL | Quality | What It Covers |
|----------|-----|---------|----------------|
| Introduction to BYTETrack (Datature Blog) | https://datature.io/blog/introduction-to-bytetrack-multi-object-tracking-by-associating-every-detection-box | 5/5 | Excellent deep-dive into ByteTrack's two-stage association approach. Explains how low-confidence detections are used in secondary matching. |
| Multiple Object Tracking Methods & Latest Advances (Roboflow) | https://blog.roboflow.com/multiple-object-tracking/ | 4/5 | Broad overview of MOT landscape. Covers detection-based approaches, IoU association, SORT, DeepSORT, and newer methods. |
| Multi-Object Tracking by Detection: A Comprehensive Guide | https://miguel-mendez-ai.com/2023/11/08/tracking-by-detection-overview | 5/5 | Thorough guide covering the full tracking-by-detection pipeline. Explains detection, association metrics (IoU, Euclidean, Mahalanobis), and track management. |
| Deep SORT: Realtime Object Tracking Guide (Ikomia) | https://www.ikomia.ai/blog/deep-sort-object-tracking-guide | 4/5 | Explains how DeepSORT extends SORT with CNN appearance features. Covers the role of Mahalanobis distance in DeepSORT's association. |
| Decoding Multi-Object Tracking: DeepSORT, ByteTrack, OC-SORT (LinkedIn) | https://www.linkedin.com/pulse/decoding-multi-object-tracking-deep-dive-deepsort-ahmad-siddiquee-4ircf | 4/5 | Comparative analysis of DeepSORT, ByteTrack, OC-SORT. Good for understanding design tradeoffs. |
| Object Tracking with YOLOv11 + ByteTrack (Medium) | https://medium.com/@beam_villa/object-tracking-made-easy-with-yolov11-bytetrack-73aac16a9f4a | 3/5 | Practical tutorial combining YOLOv11 detection with ByteTrack. Good for hands-on implementation. |
| Object Tracking in Computer Vision (viso.ai) | https://viso.ai/deep-learning/object-tracking/ | 4/5 | Comprehensive overview of tracking approaches including CNNs, RNNs, Siamese networks, and GANs for tracking. |
| Top Video Object Tracking Algorithms 2026 (Encord) | https://encord.com/blog/video-object-tracking-algorithms/ | 3/5 | Survey of current SOTA tracking algorithms with performance comparisons. |
| Hungarian Algorithm Explained (ThinkAutonomous) | https://www.thinkautonomous.ai/blog/hungarian-algorithm/ | 5/5 | Self-driving car focused explanation of Hungarian algorithm for assignment problems. Excellent visual walkthrough of cost matrix construction and optimal matching. |
| Hungarian Algorithm (Medium) | https://arshren.medium.com/hungarian-algorithm-6cde8c4065a3 | 3/5 | Step-by-step walkthrough of the assignment problem technique. |
| Hungarian Maximum Matching Algorithm (Brilliant.org) | https://brilliant.org/wiki/hungarian-matching/ | 4/5 | Mathematical treatment of the Kuhn-Munkres algorithm with proofs and examples. O(V^3) complexity analysis. |
| BoT-SORT + YOLO Explained (Labellerr) | https://www.labellerr.com/blog/bot-sort-tracking/ | 3/5 | Explains BoT-SORT's combination of motion, appearance, and camera motion compensation. |

### MOT Post-Processing

| Resource | URL | Quality | What It Covers |
|----------|-----|---------|----------------|
| OCAFI: Observation-Centric Appearance Free Interpolation | https://www.tandfonline.com/doi/full/10.1080/23311916.2025.2532808 | 4/5 | Novel interpolation method for filling detection gaps using motion information only (no appearance). Directly relevant to motion-only tracking post-processing. |
| Deep Trajectory Post-Processing and Position Projection | https://link.springer.com/article/10.1007/s11263-021-01527-y | 4/5 | Covers Gaussian smoothing, global linking for fragment merging, and trajectory refinement techniques. |
| FeatureSORT: Essential Features for Effective Tracking | https://arxiv.org/html/2407.04249 | 3/5 | Discusses Gaussian process regression for interpolation and adaptive noise covariance for Kalman filter. |

---

## Key Papers with Code

### Core Tracking Papers

| Paper | Venue | Code | What It Covers |
|-------|-------|------|----------------|
| UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation | AAAI 2024 | https://github.com/corfyi/UCMCTrack | Pure motion-based tracker. Mapped Mahalanobis Distance (MMD), ground plane Kalman filter, Process Noise Compensation. SOTA on MOT17 without appearance. >1000 FPS on CPU. |
| DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion | CVPR 2022 | https://github.com/DanceTrack/DanceTrack | Benchmark dataset with 100 videos of group dancing. Uniform appearance forces reliance on motion. 40 train / 25 val / 35 test split. |
| ByteTrack: Multi-Object Tracking by Associating Every Detection Box | ECCV 2022 | https://github.com/FoundationVision/ByteTrack | Two-stage association using high and low confidence detections. Simple yet effective. 76.6 MOTA. |
| OC-SORT: Observation-Centric SORT | CVPR 2023 | https://github.com/noahcao/OC_SORT | Pure motion-based tracker robust to occlusion and non-linear motion. Observation-centric momentum for virtual trajectory during occlusion. |
| BoT-SORT: Robust Associations Multi-Pedestrian Tracking | 2022 | https://github.com/NirAharon/BoT-SORT | Combines motion + appearance + camera motion compensation. More accurate Kalman filter state vector. |
| SORT: Simple Online and Realtime Tracking | ICIP 2016 | https://github.com/abewley/sort | The foundational tracker. Kalman filter + Hungarian algorithm. Baseline for all subsequent work. |
| Deep OC-SORT | 2023 | https://github.com/adnamad/Deep_OC_SORT | Extends OC-SORT with deep appearance features and grid-based re-identification. |
| MotionTrack: Learning Motion Predictor for Multiple Object Tracking | Neural Networks 2024 | https://arxiv.org/abs/2306.02585 | Learnable motion predictor using only trajectory information. Integrates multi-granularity motion features. |
| ETTrack: Enhanced Temporal Motion Predictor | Applied Intelligence 2024 | https://link.springer.com/article/10.1007/s10489-024-05866-4 | Transformer + TCN for long-term and short-term motion patterns. |
| Probabilistic 3D Multi-Object Tracking for Autonomous Driving | NeurIPS Workshop 2019 | https://github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking | First place NuScenes Tracking Challenge. Uses Mahalanobis distance for 3D tracking. Directly relevant to understanding MMD in UCMCTrack. |
| C-BIoU: Buffered IoU for Multi-Object Tracking | WACV 2023 | https://github.com/JackWoo0831/Yolov7-tracker/blob/master/tracker/c_biou_tracker.py | Buffers the matching space for tracking objects with irregular motions. |

### Trajectory Prediction Papers

| Paper | URL | What It Covers |
|-------|-----|----------------|
| Is Trajectory Forecasting the Key Towards Long-Term MOT? | https://openreview.net/pdf?id=3r0yLLCo4fF | Analyzes whether trajectory forecasting can improve long-term tracking. |
| Preformer MOT: Transformer-based MOT with Global Trajectory Prediction | https://www.sciencedirect.com/science/article/pii/S2667325824003601 | Transformer for global trajectory prediction in MOT. |
| P2FTrack: Multi-Object Tracking with Motion Prior and Feature Posterior | https://dl.acm.org/doi/full/10.1145/3700443 | Combines motion priors with learned features for association. |

---

## Educational GitHub Repositories

| Repository | URL | Quality | What It Covers |
|------------|-----|---------|----------------|
| Kalman and Bayesian Filters in Python (rlabbe) | https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python | 5/5 | **The definitive free resource.** Full book as Jupyter notebooks. Covers Kalman filters, EKF, UKF, particle filters with exercises and solutions. Builds intuition, not just proofs. Online readable at https://rlabbe.github.io/Kalman-and-Bayesian-Filters-in-Python/ |
| FilterPy Library | https://github.com/rlabbe/filterpy | 5/5 | Companion library to the book above. Implements KF, EKF, UKF, particle filters, H-infinity, and smoothers. Well-documented at https://filterpy.readthedocs.io/en/latest/ |
| BoxMOT: Pluggable SOTA Tracking Modules | https://github.com/mikel-brostrom/boxmot | 5/5 | Unified framework for running SORT, DeepSORT, ByteTrack, BoT-SORT, OC-SORT, and more. CLI + Python API. Supports MOT17, MOT20, DanceTrack evaluation. Excellent for benchmarking. |
| SORT - Original Implementation | https://github.com/abewley/sort | 5/5 | Clean, minimal implementation. ~260 lines of Python. Best starting point for understanding tracking-by-detection. |
| Advanced SORT Implementation | https://github.com/danbochman/SORT | 4/5 | Extended SORT with multiple metric methods. Good for learning different association strategies. |
| Educational SORT Implementation | https://github.com/arunm8489/Sort-Object-Tracking | 4/5 | Explicitly designed as a baseline and testbed. Minimal but well-documented. |
| Multi-Object Tracker Library (adipandas) | https://github.com/adipandas/multi-object-tracker | 4/5 | Clean Python library with documentation at https://adipandas.github.io/multi-object-tracker/. Multiple tracker implementations. |
| motpy: Tracking-by-Detection Library | https://github.com/wmuron/motpy | 3/5 | Lightweight library with IOU + Kalman filter baseline. Good for quick experiments. |
| Multi-Object Tracking in Python (PMBM Filter) | https://github.com/kharitonov-ivan/multi-object-tracking-in-python | 4/5 | Implements advanced probabilistic methods including PMBM filter. Includes tutorial notebooks for Colab. Useful for understanding Bayesian tracking beyond Kalman. |
| Awesome Multiple Object Tracking | https://github.com/luanshiyinyang/awesome-multiple-object-tracking | 4/5 | Curated list of MOT papers, datasets, and code repositories. Good for staying current. |
| Yolov7-tracker (Multi-Tracker Framework) | https://github.com/JackWoo0831/Yolov7-tracker | 4/5 | Unified framework for YOLO X/v3-v12 with SORT, DeepSORT, ByteTrack, BoT-SORT, C-BIoU. Supports MOT17 and VisDrone. |
| Kalman Tracking Single Camera | https://github.com/marwankefah/Kalman_Tracking_Single_Camera | 3/5 | Unofficial SORT implementation with YOLOv4 (DarkNet) example. Good for understanding the detector-tracker pipeline. |
| khmot: Hungarian + Kalman MOT | https://github.com/r7vme/khmot | 3/5 | Minimal tracker based on Hungarian algorithm + Kalman filter. Good for learning the core components. |

---

## Online Courses

### Kalman Filtering and State Estimation

| Course | Platform | URL | Quality | What It Covers |
|--------|----------|-----|---------|----------------|
| Kalman Filter Boot Camp (and State Estimation) | Coursera (Univ. of Colorado) | https://www.coursera.org/learn/kalman-filter-boot-camp-state-estimation | 5/5 | Theoretical foundations of state-space models and stochastic systems. Derives the Kalman filter from first principles. University-level rigor with practical applications. |
| Applied Kalman Filtering Specialization | Coursera (Univ. of Colorado) | https://www.coursera.org/specializations/kalman-filtering-applied | 5/5 | Multi-course specialization. Design and implement linear/nonlinear Kalman filters and particle filters in Octave. Hands-on coding exercises. |
| Advanced Kalman Filtering and Sensor Fusion | Udemy | https://www.udemy.com/course/advanced-kalman-filtering-and-sensor-fusion/ | 5/5 | Best practical course. C++ simulation for autonomous vehicles. Covers EKF, UKF with capstone project implementing UKF for self-driving cars. |
| Optimization and State Estimation Fundamentals | Udemy | https://www.udemy.com/course/optimization-and-state-estimation-algorithms-101/ | 3/5 | Theory + MATLAB implementation. Covers optimization foundations that underpin state estimation. |

### Computer Vision and Tracking

| Course | Platform | URL | Quality | What It Covers |
|--------|----------|-----|---------|----------------|
| CS231N: Deep Learning for Computer Vision | Stanford Online | https://cs231n.stanford.edu/ | 5/5 | Foundational deep learning for vision. While not tracking-specific, provides essential CNN/attention/transformer background used in modern trackers. |
| CS231A: Computer Vision, From 3D Perception to 3D Reconstruction | Stanford | http://web.stanford.edu/class/cs231a/ | 4/5 | Covers 6D pose estimation, object tracking, optical flow, depth estimation. More directly relevant to tracking than CS231N. |
| Artificial Intelligence for Robotics | Udacity (Stanford / Sebastian Thrun) | https://www.classcentral.com/course/udacity-artificial-intelligence-for-robotics-319 | 5/5 | Covers probabilistic inference, localization, tracking, and control for robotics. Taught by Sebastian Thrun (co-author of Probabilistic Robotics). Directly applicable to motion-based tracking. |
| CS 226: Statistical Techniques in Robotics | Stanford | http://cs226.stanford.edu/ | 4/5 | Probabilistic robotics foundations including recursive Bayesian filtering, EKF, particle filters, UKF. |
| Microsoft Computer Vision Recipes: Multi-Object Tracking | Microsoft (GitHub) | https://microsoft.github.io/computervision-recipes/scenarios/tracking/FAQ.html | 3/5 | Practical FAQ and recipes for MOT implementation. Good supplementary resource. |
| Kalman Filter for Object Tracking (Lecture Book) | Predictive Science Lab | https://predictivesciencelab.github.io/data-analytics-se/lecture20/hands-on-20.1.html | 3/5 | Interactive lecture with hands-on exercises for Kalman filter in tracking context. |

### Probabilistic Robotics (Relevant to Tracking)

| Course | Platform | URL | Quality | What It Covers |
|--------|----------|-----|---------|----------------|
| Probabilistic Robotics (Textbook) | MIT Press (Thrun, Burgard, Fox) | https://robots.stanford.edu/probabilistic-robotics/ppt/ | 5/5 | The foundational textbook for Bayesian state estimation in robotics. Covers Kalman filters, particle filters, SLAM. Slides available at the linked URL. Directly applicable to understanding motion models in tracking. |

---

## Reference Papers (No Code, But Essential Reading)

| Paper | URL | Why It Matters |
|-------|-----|---------------|
| DanceTrack (CVPR 2022) | https://arxiv.org/abs/2111.14690 | Defines the benchmark this project targets. Understand the dataset characteristics. |
| UCMCTrack (AAAI 2024) | https://arxiv.org/abs/2312.08952 | The base tracker for this project. Essential for understanding MMD, CMD, and PNC. |
| ByteTrack (ECCV 2022) | https://arxiv.org/abs/2110.06864 | Two-stage association strategy used in many modern trackers. |
| Hungarian Algorithm | https://en.wikipedia.org/wiki/Hungarian_algorithm | Reference for the O(n^3) assignment algorithm used in data association. |
| Data Association (CSE598C Lecture Notes) | https://www.cse.psu.edu/~rtc12/CSE598C/datassocPart1.pdf | Robert Collins' lecture notes on data association fundamentals. |
| MOT Review: Retrospective and Emerging Trend (2025) | https://link.springer.com/article/10.1007/s10462-025-11212-y | Latest comprehensive survey of MOT methods. |
| Deep Learning in Video MOT: A Survey | https://arxiv.org/abs/1907.12740 | Foundational survey of deep learning approaches to MOT. |
| Trajectory Prediction in Dynamic Object Tracking: A Critical Study | https://arxiv.org/html/2506.19341v1 | Analysis of trajectory prediction methods and their impact on tracking. |

---

## Recommended Learning Path

For someone working on motion-only tracking (like UCMCTrack on DanceTrack):

1. **Start here**: "How a Kalman Filter Works, in Pictures" (Bzarg) + "Kalman and Bayesian Filters in Python" book (chapters 1-8)
2. **Understand SORT**: Read the original SORT code (~260 lines) at github.com/abewley/sort
3. **Learn association**: Hungarian algorithm tutorial (ThinkAutonomous) + Data Association lecture notes (CSE598C)
4. **Study ByteTrack**: Datature blog post + ByteTrack paper for two-stage association
5. **Deep dive into UCMCTrack**: Read the AAAI 2024 paper, understand MMD, CMD, and ground plane projection
6. **Advanced motion**: OC-SORT paper for handling occlusion, MotionTrack for learned motion prediction
7. **Post-processing**: Study fragment merging and trajectory interpolation techniques (OCAFI, Gaussian smoothing)
8. **Course work**: Coursera "Applied Kalman Filtering" specialization for rigorous foundations
