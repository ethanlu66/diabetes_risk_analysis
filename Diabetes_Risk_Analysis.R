### LOAD LIBRARIES
library(class)
library(rpart)
library(rpart.plot)
library(ROCR)


### SET SEED
set.seed(611)


### READ DATA
setwd("C:/Data")
data=read.csv("diabetes-dataset.csv")


### CONVERTING CATEGORICAL VARIABLES TO FACTORS
head(data)
data$hypertension = as.factor(data$hypertension)
data$heart_disease = as.factor(data$heart_disease)
data$diabetes = as.factor(data$diabetes)


### EXPLORING ASSOCIATION
## Numerical variables
par(mfrow = c(2, 2))

# Age
boxplot(data$age ~ data$diabetes,
        main = "Box Plot of Age by Diabetes",
        xlab = "Diabetes", 
        ylab = "Age", 
        col = c("red", "blue"))
age_stats = boxplot(data$age ~ data$diabetes, plot = FALSE);age_stats

# BMI
boxplot(data$bmi ~ data$diabetes, 
        main = "Box Plot of BMI by Diabetes",
        xlab = "Diabetes", 
        ylab = "BMI", 
        col = c("red","blue")) # BMI
bmi_stats = boxplot(data$bmi ~ data$diabetes, plot = FALSE);bmi_stats

# HbA1c Level
boxplot(data$HbA1c_level ~ data$diabetes, 
        main = "Box Plot of HbA1c Level by Diabetes",
        xlab = "Diabetes", 
        ylab = "HbA1c Level", 
        col = c("red", "blue")) # HbA1c Level
HbA1c_stats = boxplot(data$HbA1c_level ~ data$diabetes, plot = FALSE);HbA1c_stats

# Blood Glucose Level
boxplot(data$blood_glucose_level ~ data$diabetes,
        main = "Box Plot of Blood Glucose Level by Diabetes",
        xlab = "Diabetes", 
        ylab = "Blood glucose level", 
        col = c("red", "blue")) # HbA1c Level
glc_stats = boxplot(data$blood_glucose_level ~ data$diabetes, plot = FALSE);glc_stats


## Categorical variables
# Gender
gen_ptab = prop.table(table(data$gender,data$diabetes), margin=1) 
colnames(gen_ptab) = c("No Diabetes", "Diabetes")
gen_ptab

# Hypertension
hyp_ptab = prop.table(table(data$hypertension,data$diabetes),margin=1) # Hypertension
rownames(hyp_ptab) = c("No hypertension", "Hypertension")
colnames(hyp_ptab) = c("No Diabetes", "Diabetes")
hyp_ptab

hyp_odds = hyp_ptab[2,2] / hyp_ptab[2,1]
no_hyp_odds = hyp_ptab[1,2] / hyp_ptab[1,1]
hyp_or = hyp_odds / no_hyp_odds; hyp_or

# Heart disease
hd_ptab = prop.table(table(data$heart_disease,data$diabetes),margin=1) # Heart Disease
rownames(hd_ptab) = c("No heart disease", "Heart disease")
colnames(hd_ptab) = c("No Diabetes", "Diabetes")
hd_ptab

hd_odds = hd_ptab[2,2] / hd_ptab[2,1]
no_hd_odds = hd_ptab[1,2] / hd_ptab[1,1]
hd_or = hd_odds / no_hd_odds; hd_or

# Smoking
smoking_ptab = prop.table(table(data$smoking_history,data$diabetes),margin=1) # Smoking History
rownames(smoking_ptab) = c("Currently smoking", 
                           "Smoked sometimes but not often",
                           "Smoked before but has completely quit", 
                           "Never smoked before, will not smoke in future",
                           "No info", 
                           "Not smoking before, not sure for future")
colnames(smoking_ptab) = c("No Diabetes", "Diabetes")
smoking_ptab


### BUILDING MODELS
## Remove input variables with weak association
model_data = data[,c("age", "hypertension", "heart_disease",
                     "bmi", "HbA1c_level", "blood_glucose_level",
                     "diabetes")]

## Taking sample of data (10000)
table(model_data$diabetes) #8500 have diabetes, 91500 no diabetes
diabetes_rows = model_data[which(model_data$diabetes==1),]
no_diabetes_rows = model_data[which(model_data$diabetes==0),]
sample_index_diabetes = sample(1:8500, size = 850)
sample_index_no_diabetes = sample(1:91500, size = 9150)
diabetes_sample = diabetes_rows[sample_index_diabetes,]
no_diabetes_sample = no_diabetes_rows[sample_index_no_diabetes,]

## Splitting data into 5 folds
sample_folds_1 = sample(rep(1:5, length.out = 850))
sample_folds_2 = sample(rep(1:5, length.out = 9150))


## Model 1: KNN
# Scale data
num_cols = c("age", "bmi", "HbA1c_level", "blood_glucose_level")
knn_diabetes_sample = diabetes_sample
knn_diabetes_sample[,num_cols] = scale(knn_diabetes_sample[,num_cols])
knn_no_diabetes_sample = no_diabetes_sample
knn_no_diabetes_sample[,num_cols] = scale(knn_no_diabetes_sample[,num_cols])

# Type 1 error of k values with 5-Fold CV
knn_t1_error = numeric(51)
knn_t2_error = numeric(51)
for (j in 1:51){
  k = 2*j -1
  t1_error=numeric(5)
  t2_error = numeric(5)
  for (i in 1:5){
    test_diabetes = which(sample_folds_1 == i)
    test_no_diabetes = which(sample_folds_2 == i)
    train_diabetes = knn_diabetes_sample[-test_diabetes,]
    train_no_diabetes = knn_no_diabetes_sample[-test_no_diabetes,]
    test = rbind(knn_diabetes_sample[test_diabetes,],
                 knn_no_diabetes_sample[test_no_diabetes,])
    train = rbind(train_diabetes,train_no_diabetes)
    
    train.x = train[,c("age","hypertension","heart_disease"
                       , "bmi", "HbA1c_level", "blood_glucose_level")]
    train.y = train[,"diabetes"]
    test.x = test[,c("age","hypertension","heart_disease"
                     , "bmi", "HbA1c_level", "blood_glucose_level")]
    test.y = test[,"diabetes"]
    
    knn.pred = knn(train.x,test.x,train.y,k=k)
    cmatrix=table(test.y, knn.pred)
    t1_error[i] = cmatrix[1,2] / (cmatrix[1,1]+cmatrix[1,2])
    t2_error[i] = cmatrix[2,1] / (cmatrix[2,2]+cmatrix[2,1])
  }
  
  knn_t1_error[j] = mean(t1_error)
  knn_t2_error[j] = mean(t2_error)
  }

# Visualisation of Type 1 and 2 error rates
par(mfrow = c(1,1))
kvals = seq(1, 101, by = 2)
plot(knn_t1_error~kvals, type = "l", col = "red", lwd = 2,
     ylim = c(0, max(c(knn_t1_error, knn_t2_error))),
     xlab = "Value of k", 
     ylab = "Error rate",
     main = "Type I vs Type II Error for different k")
lines(knn_t2_error~kvals, col = "blue", lwd = 2)
legend(60,0.6, 
       legend = c("Type I", "Type II"),
       col = c("red", "blue"), lwd = 2)

# Finding best k value
data.frame(knn_t1_error, knn_t2_error)
total_error = knn_t1_error + knn_t2_error
which(total_error == min(total_error))
total_error[1]
plot(total_error ~ kvals, type = "l", col = "purple",lwd = 2,
     xlab = "Value of k",
     ylab = "Total Error",
     main = "Total Error for different k")
total_error[2]
((knn_t1_error[2]-knn_t1_error[1])/knn_t1_error[1])*100
# % change in Type 1 error
((knn_t2_error[2]-knn_t2_error[1])/knn_t2_error[1])*100
# % change in Type 2 error

## Model 2: Decision Tree
# Type 1 error of cp values with 5-Fold CV
dt_t1_error = numeric(20)
dt_t2_error = numeric(20)
for (j in 1:20){
  cp_val = 0.0001*j
  error=numeric(5)
  for (i in 1:5){
    test_diabetes = which(sample_folds_1==i)
    test_no_diabetes = which(sample_folds_2==i)
    train_diabetes = diabetes_sample[-test_diabetes,]
    train_no_diabetes = no_diabetes_sample[-test_no_diabetes,]
    test = rbind(diabetes_sample[test_diabetes,],no_diabetes_sample[test_no_diabetes,])
    train = rbind(train_diabetes,train_no_diabetes)
    test.input = test[,c("age", "hypertension", "heart_disease", "bmi",
                         "HbA1c_level", "blood_glucose_level")]
    test.response = test[,"diabetes"]
    
    dt = rpart(diabetes ~., method="class", data=train,
               control=rpart.control(cp=cp_val),
               parms=list(split='information'))
    dt.pred = predict(dt, newdata = test, type = "class")
    
    cmatrix=table(test.response, dt.pred)
    t1_error[i] = cmatrix[1,2] / (cmatrix[1,1]+cmatrix[1,2])
  }
  dt_t1_error[j] = mean(t1_error)
}

# Visualisation of best cp value
cp_values = seq(0.0001, 0.002, length.out = 20)
plot(dt_t1_error~cp_values, type = "l",
     xlab = "cp value",
     ylab = "Type 1 Error",
     main = "Type 1 Error for different cp values",
     col = "blue", lwd = 2)

# Finding best cp value
min(dt_t1_error)
which(dt_t1_error == min(dt_t1_error))


## Model 3: Logistic Regression
sample_data = rbind(diabetes_sample,no_diabetes_sample)
lr_model = glm(diabetes~., data = sample_data,family = binomial)
summary(lr_model)


### COMPARING MODELS
## Model 1: KNN
num_cols = c("age", "bmi", "HbA1c_level", "blood_glucose_level")
knn_data = model_data
knn_data[, num_cols] = scale(knn_data[, num_cols])
knn_data_x = knn_data[, c("age", "hypertension", "heart_disease", 
                  "bmi", "HbA1c_level", "blood_glucose_level")]
knn_data_y = model_data$diabetes
knn_pred_y = knn(knn_data_x, knn_data_x, knn_data_y, k=3, prob=TRUE)
knn_matrix = table(knn_data_y, knn_pred_y)
knn_tpr = knn_matrix[2,2]/(knn_matrix[2,2] + knn_matrix[2,1])
knn_prec = knn_matrix[2,2]/(knn_matrix[2,2] + knn_matrix[1,2])
knn_tpr
knn_prec

knn_prob_major = attr(knn_pred_y, "prob")
knn_prob = ifelse(knn_pred_y == 1, knn_prob_major, 1-knn_prob_major)
knn_pred = prediction(knn_prob, knn_data_y) 
knn_perf = performance(knn_pred , "tpr", "fpr")
plot(0, 0, type="n", xlim=c(0,1), ylim=c(0,1),
     xlab="False Positive Rate", 
     ylab="True Positive Rate",
     main="ROC Curves for Different Models")
plot (knn_perf, add = TRUE, col = "red", lwd =2) 
abline (a=0, b=1, col ="blue", lty =3) 
knn_auc = performance(knn_pred , "auc")@y.values[[1]]
knn_auc

## Model 2: Decision Tree
model_data_x = model_data[,c("age", "hypertension", "heart_disease", "bmi",
                            "HbA1c_level", "blood_glucose_level")]
model_data_y = model_data$diabetes
dt_final = rpart(diabetes ~., method="class", data=model_data,
           control=rpart.control(cp=0.0018),
           parms=list(split='information'))
dt_pred_y = predict(dt_final, newdata = model_data_x, type = "class")
dt_matrix = table(model_data_y, dt_pred_y)
dt_tpr = dt_matrix[2,2]/(dt_matrix[2,2] + dt_matrix[2,1])
dt_prec = dt_matrix[2,2]/(dt_matrix[2,2] + dt_matrix[1,2])
dt_tpr
dt_prec

dt_prediction = predict(dt_final, newdata = model_data_x, type = "prob") 
yes_prob = dt_prediction[, c("1")]
dt_pred = prediction(yes_prob, model_data_y) 
dt_perf = performance(dt_pred , "tpr", "fpr")
plot (dt_perf, add = TRUE, col = "blue", lwd =2) 
dt_auc = performance(dt_pred , "auc")@y.values[[1]]
dt_auc

## Model 3: Logistic Regression
lr_final = glm(diabetes~., data = model_data,family = binomial)
lr_prob = predict(lr_final, newdata = model_data_x, type = "response")
lr_pred_y = ifelse(lr_prob>=0.5, 1, 0)
lr_matrix = table(model_data_y, lr_pred_y)
lr_tpr = lr_matrix[2,2]/(lr_matrix[2,2] + lr_matrix[2,1])
lr_prec = lr_matrix[2,2]/(lr_matrix[2,2] + lr_matrix[1,2])
lr_tpr
lr_prec

lr_pred = prediction(lr_prob, model_data_y) 
lr_perf = performance(lr_pred , "tpr", "fpr")
plot (lr_perf, add = TRUE, col = "green", lwd =2) 
legend("bottomright", 
       legend = c("KNN", "Decision Tree", "Logistic Regression"),
       col = c("red", "blue", "green"), lwd = 1)
lr_auc = performance(lr_pred , "auc")@y.values[[1]]
lr_auc

