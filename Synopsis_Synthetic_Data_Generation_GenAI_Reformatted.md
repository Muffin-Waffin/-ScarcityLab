_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

# **ACROPOLIS INSTITUTE OF TECHNOLOGY AND RESEARCH Department of Computer Science & Engineering (Data Science)** 

**Synopsis** 

On 

## **“Synthetic Data Generation for Training Data-Scarce Models Using Generative AI”** 

_A Research Synopsis on Generative AI, Synthetic Data, and Machine Learning Under Data Scarcity_ 

_Semester V — Academic Year 2026–2027_ 

# **1. INTRODUCTION** 

Machine-learning systems often require large quantities of representative and high-quality training data. In many real-world applications, however, data collection and annotation are expensive, time-consuming, privacy-sensitive, or difficult because important classes occur only rarely. Generative AI provides a potential solution by learning the underlying structure of an existing dataset and producing additional synthetic samples that resemble the real data without directly collecting new observations. 

This project aims to investigate whether synthetic data generated using generative models can improve the performance of machine-learning models when only a limited amount of real training data is available. The study will focus on tabular classification data and compare multiple synthetic-data generation approaches with a real-data-only baseline. Synthetic samples will be evaluated not only by downstream predictive performance but also by statistical similarity, data quality, class balance, and potential memorisation or privacy concerns. 

# **2. PROBLEM STATEMENT** 

Conventional machine-learning development assumes access to sufficient labelled training data. In data-scarce settings, reducing the size of the training set can lead to unstable models, poor minority-class detection, and reduced generalisation. Although synthetic data generation can increase the apparent size of a dataset, simply adding synthetic samples 

1 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

does not guarantee improved model performance. Poorly generated samples may distort feature distributions, introduce unrealistic combinations, amplify bias, or contribute little useful information. 

The problem addressed by this project is therefore: _can generative-AI-based synthetic data generation reliably improve machine-learning performance under different levels of realdata scarcity, and how can the quality and usefulness of the generated data be measured?_ 

# **3. OBJECTIVES** 

- To study synthetic data generation techniques for data-scarce tabular machinelearning problems. 

- To generate synthetic samples using approaches such as CTGAN, TVAE, and a statistical baseline such as Gaussian Copula. 

- To compare machine-learning performance using real-only data and real-plussynthetic training data. 

- To investigate the effect of different synthetic-data quantities under controlled levels of data scarcity. 

- To evaluate synthetic data using predictive utility, statistical similarity, data quality, and basic privacy / memorisation checks. 

- To identify conditions under which synthetic data helps or fails to improve downstream model performance. 

# **4. LITERATURE REVIEW** 

Synthetic data generation has developed from statistical sampling and probabilistic modelling toward deep generative learning. Traditional approaches such as Gaussian mixture models and copula-based methods attempt to reproduce marginal distributions and dependencies between variables. Generative Adversarial Networks (GANs) introduced a framework in which a generator and discriminator learn through adversarial training, and specialised architectures such as CTGAN were proposed to handle mixed-type tabular data more effectively. 

2 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

Variational Autoencoders (VAEs) provide another generative framework by learning a latent representation from which new samples can be decoded. Tabular VAEs and related methods can model complex feature relationships while providing a comparatively stable training procedure. More recent research has also explored diffusion-based generative models for tabular data, indicating a growing research direction for high-fidelity synthetic data. 

Prior studies generally evaluate synthetic data from two complementary perspectives: fidelity, meaning how closely the synthetic dataset resembles the real distribution, and utility, meaning whether models trained with synthetic data perform effectively on realworld test data. A recurring challenge is that high statistical similarity does not necessarily imply better predictive performance. Conversely, synthetic data may help a particular downstream task while still failing to reproduce every property of the original dataset. This project builds on these directions by explicitly varying the amount of available real data and the amount of synthetic augmentation. The resulting experiments are intended to study the relationship between data scarcity, generation method, synthetic-data volume, and downstream classification performance. 

# **5. PROPOSED METHODOLOGY** 

## **5.1 Dataset Selection and Data-Scarcity Simulation** 

A publicly available tabular classification dataset will be selected, with preference for a dataset containing both majority and minority classes. The original dataset will be divided into a training portion and a strictly held-out real test set. Different training-data scarcity levels, such as 10%, 25%, 50%, and 75% of the available real training data, will be created while keeping the real test set unchanged. 

## **5.2 Data Preprocessing** 

Data preprocessing will include handling missing values, encoding categorical variables, checking ranges and outliers, and separating the training and test data before synthetic generation. Preprocessing steps will be fitted only on the training portion to reduce 

3 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

information leakage. Class distributions and feature relationships will be documented before and after synthetic generation. 

## **5.3 Synthetic Data Generation** 

Multiple generation approaches will be implemented. CTGAN will be used as a GANbased tabular generator, TVAE as a variational autoencoder-based generator, and Gaussian Copula as a statistical baseline. Each generator will be trained only on the corresponding real training subset and will produce controlled quantities of synthetic samples for augmentation. 

## **5.4 Model Development** 

The downstream task will use supervised classification models. A classical baseline such as Logistic Regression will be compared with tree-based models such as Random Forest and XGBoost. Each model will be trained under multiple conditions: real-only training and real-plus-synthetic training. The same real test set will be used for all experiments to ensure a fair comparison. 

## **5.5 Evaluation of Synthetic Data** 

Synthetic data will be evaluated at three levels. First, predictive utility will be measured using Accuracy, Precision, Recall, F1-score, ROC-AUC and, where class imbalance is substantial, PR-AUC. Second, statistical fidelity will be examined through feature distributions, summary statistics, correlations, and appropriate statistical-distance measures. Third, data quality and privacy will be assessed by checking invalid records, duplicates, nearest-neighbour similarity, and signs of excessive memorisation. 

## **5.6 Explainability and Comparative Analysis** 

Model behaviour will be interpreted using feature-importance methods such as SHAP where appropriate. Results will be compared across different scarcity levels, generation methods, synthetic-to-real ratios, and downstream models. The analysis will focus on identifying when synthetic data provides measurable benefit rather than assuming that more generated data is always better. 

4 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

# **6. SYSTEM ARCHITECTURE** 

The proposed system follows a modular pipeline, moving from the public tabular dataset through preprocessing and scarcity simulation, synthetic-data generation, model training, and finally to a multi-perspective evaluation stage, as shown in Fig.1. 



<!-- Start of picture text -->
Public Tabular Dataset<br>Preprocessing &<br>Data-Scarcity Simulation<br>(10% / 25% / 50% / 75% real data)<br>Real Training Subset<br>(scarcity-controlled)<br>CTGAN TVAE Gaussian Copula<br>(GAN-based) (VAE-based) (statistical baseline)<br>Synthetic Data + Real Training Data<br>(controlled synthetic-to-real ratios)<br>Downstream ML Models<br>(Logistic Regression / Random Forest / XGBoost)<br>Real Held-out Test Set<br>(unchanged across all runs)<br>Evaluation:<br>Predictive Utility, Statistical Fidelity,<br>Data Quality & Privacy Checks<br>Explainability (SHAP) &<br>Comparative Analysis Across<br>Scarcity Levels / Methods / Ratios<br>Reported Results & Documented<br>Limitations / Ethical Considerations<br><!-- End of picture text -->

Fig.1. Proposed System Architecture for Synthetic Data Generation and Evaluation. 

Data flows from the public tabular dataset into a preprocessing stage that simulates controlled data-scarcity levels. The resulting real training subset is supplied independently to three synthetic-data generators (CTGAN, TVAE, and Gaussian Copula), whose outputs are combined with the real training data in controlled synthetic-to-real ratios. The combined data trains downstream classifiers, which are evaluated on an unchanged real 

5 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

held-out test set. In parallel, statistical fidelity, data quality, and privacy indicators are computed so that predictive performance is never treated as the only measure of success, and all results are reported alongside explainability analysis and documented limitations. 

# **7. TOOLS AND TECHNOLOGIES** 

**TABLE 1. PROPOSED TOOLS AND TECHNOLOGIES** 

|**CATEGORY**|**TOOLS / LIBRARIES**|
|---|---|
|Programming Language|Python|
|Data Handling|Pandas, NumPy|
|Machine Learning|scikit-learn (Logistic Regression, Random Forest), XGBoost|
|Synthetic Data|SDV, CTGAN, TVAE, Gaussian Copula|
|Statistical Analysis|SciPy, statistical-distance and correlation analysis|
|Visualization|Matplotlib, Seaborn|
|Development|Jupyter Notebook / Google Colab, Git|
|Optional Deployment|Streamlit|



# **8. EXPECTED OUTCOME** 

The project is expected to produce a working experimental framework that can generate synthetic tabular data under controlled data-scarcity conditions and quantify its effect on downstream machine-learning performance. The study is expected to provide comparative results for CTGAN, TVAE, and a statistical baseline, together with visual and numerical evidence of distributional similarity and data quality. The final output will identify whether synthetic augmentation consistently helps, the data-scarcity levels at which it is most useful, and whether excessive synthetic augmentation can reduce or distort model performance. 

# **9. RESEARCH CONTRIBUTION / NOVELTY** 

The proposed work is not limited to generating synthetic records. Its central contribution is an experimental study of the interaction between real-data scarcity, synthetic-data volume, generation method, and downstream machine-learning performance. By 

6 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

evaluating several generators under controlled conditions and using an untouched real test set, the project aims to distinguish synthetic-data fidelity from actual task utility. A further contribution is the inclusion of basic data-quality and privacy-oriented checks alongside predictive metrics. This provides a more complete evaluation framework in which synthetic data is considered useful only when it is sufficiently realistic, valid, and beneficial for the intended machine-learning task. 

# **10. ETHICAL CONSIDERATIONS** 

- **Data provenance and licensing:** Only datasets with appropriate public-access and research-use conditions will be used. 

- **Privacy:** Synthetic data will not automatically be treated as anonymous. Similarity and memorisation checks will be used to identify potential leakage of real records. 

- **Bias amplification:** Generative models can reproduce or amplify biases present in the source data. Class distributions and subgroup behaviour will be examined where relevant information is available. 

- **Synthetic-data misuse:** Generated records may appear realistic while containing invalid or misleading relationships. Results will therefore be accompanied by quality checks and limitations. 

- **Reproducibility:** Random seeds, preprocessing choices, model settings, and experimental configurations will be documented as far as practical. 

- **Responsible interpretation:** Improvement on one downstream model or dataset will not be presented as proof that synthetic data is universally beneficial. 

# **11. REFERENCES** 

[1] Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., and Bengio, Y., “Generative Adversarial Nets,” Advances in Neural Information Processing Systems (NeurIPS), 2014. 

[2] Kingma, D. P. and Welling, M., “Auto-Encoding Variational Bayes,” International Conference on Learning Representations (ICLR), 2014. 

7 

_Synopsis: Synthetic Data Generation for Training Data-Scarce Models Using Generative AI_ 

[3] Kotelnikov, A., Baranchuk, D., Rubachev, I., and Babenko, A., “TabDDPM: Modelling Tabular Data with Diffusion Models,” Proceedings of the 40th International Conference on Machine Learning (ICML), 2023. 

[4] Lundberg, S. M. and Lee, S.-I., “A Unified Approach to Interpreting Model Predictions,” Advances in Neural Information Processing Systems (NeurIPS), 2017. 

[5] McLachlan, G. J. and Peel, D., Finite Mixture Models, Wiley, 2000. 

[6] Patki, N., Wedge, R., and Veeramachaneni, K., “The Synthetic Data Vault,” IEEE International Conference on Data Science and Advanced Analytics (DSAA), 2016. 

[7] Pedregosa, F. et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011. 

[8] SDV Consortium, “Synthetic Data Vault documentation and open-source ecosystem for synthetic data generation,” project documentation. 

[9] Xu, L., Mao, B., and Veeramachaneni, K., “A Framework for Generating Synthetic Tabular Data,” Proceedings of the VLDB Endowment, 2019. 

[10] Xu, L., Skoularidou, M., Cuesta-Infante, A., and Veeramachaneni, K., “Modeling Tabular Data using Conditional GAN,” Advances in Neural Information Processing Systems (NeurIPS), 2019. 

### **Guided By:** 

Dr. Pawan Makija 

**External Mentor:** 

Aryan Singh Tomar 

**Project In-Charge:** 

Dr. Brajesh Chaturvedi 

### **Group Members:** 

Garv Singh Pawar (0827CD241029) Aditya Soni (0827CD241007) Aarya Jain (0827CD241003) Aryan Gaur (0827CD241016) 

8 

