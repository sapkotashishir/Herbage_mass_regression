# %%
# importing libraries
import os
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow .keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model
import pandas as pd

# %%
# set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# %%
# load and prepare the dataset 
total_dataset = pd.read_csv('./Data/Images_CNN/image_manifest_data.csv')
total_dataset = total_dataset[total_dataset['herbage_mass']>=0]
print(f"Dataset shape: {total_dataset.shape}")
print(f"Herbage mass statistics:\n{total_dataset.describe()}")
total_dataset.head()

# %%
import matplotlib.pyplot as plt 
import seaborn as sns 

fig, (ax1, ax2) = plt.subplots(1,2, figsize =(12,6))

#left plot: herbage mass 
sns.boxplot(y = total_dataset["herbage_mass"], ax = ax1)
ax1.set_title("Herbage_mass")
ax1.set_ylabel("Herbage_mass (kg/ha)")

# right plot : plant height 
sns.boxplot(y = total_dataset['plant_height'], ax = ax2)
ax2.set_title("Plant Height")
ax2.set_ylabel("Plant Height (cm)")

plt.tight_layout()
plt.show()

# %%
total_dataset.columns

# %%
#train test split
train_df , test_df = train_test_split(
    total_dataset, 
    train_size=0.8,
    shuffle=True, 
    random_state=42
    )
print(f"Train samples : {len(train_df)}")
print(f"Test samples : {len(test_df)}")

# %%
# now we will prepare the numerical dataseta and the target data after scaling 
from sklearn.preprocessing import StandardScaler 

#define the numerical columns you want to use 

num_cols = ['plant_height','R_mean', 'G_mean', 'B_mean', 'ExG', 'GLI', 'NGRDI', 'MGRVI', 'CIVE','R_G_ratio']
target_col = 'herbage_mass'
#scale the features 
feat_scaler = StandardScaler()

train_df[num_cols] = feat_scaler.fit_transform(train_df[num_cols])
test_df[num_cols] = feat_scaler.transform(test_df[num_cols])


# %%
# createing data generators with proper preprocessing for efficientnet
# Training generator with augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,  # EfficientNet preprocessing!
    rotation_range=20,         
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.001,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='reflect'
)

# Validation generator - NO AUGMENTATION, only preprocessing
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# Create generators
BATCH_SIZE = 32  # Increased from 16
IMG_SIZE = 128

# %% [markdown]
# #### Now we create a wrapper function that pulls the corresponding numerical data from the dataframe 

# %%
def multi_input_wrapper(df, base_generator, num_cols): 
    while True : 
        #for images and their corresponding labesl 
        images, labels = next(base_generator)

        # now we need to match the rows in dataframe with the current batch 
        current_index = (base_generator.batch_index -1)%len(base_generator)
        start = current_index*base_generator.batch_size
        end = start + len(images)

        # extract the numerical data from 
        indices = base_generator.index_array[start:end]
        numerical_data = df.iloc[indices][num_cols].values

        # yeild the combined input 
        yield (images, numerical_data), labels 

base_train_gen = train_datagen.flow_from_dataframe(
    train_df, 
    x_col = 'img_file', 
    y_col = target_col, 
    target_size = (IMG_SIZE, IMG_SIZE), 
    batch_size = BATCH_SIZE, 
    class_mode = 'raw', 
    shuffle = False,
    seed = 42
)

base_val_gen = val_datagen.flow_from_dataframe(
    test_df, 
    x_col = 'img_file', 
    y_col = target_col, 
    target_size = (IMG_SIZE, IMG_SIZE), 
    batch_size = BATCH_SIZE,           
    class_mode = 'raw', 
    shuffle = False
)

# You will need to re-wrap them so the wrapper catches the updated generator
train_generator_multi = multi_input_wrapper(train_df, base_train_gen, num_cols)
val_generator_multi = multi_input_wrapper(test_df, base_val_gen, num_cols)

# %%
from tensorflow.keras.layers import Concatenate

def create_multi_input_model(num_features, input_shape=(128, 128, 3), freeze_base=True):
    # --- Branch 1: Image Input (Your existing EfficientNet) ---
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = not freeze_base
    
    image_input = tf.keras.Input(shape=input_shape, name='image_input')
    x = base_model(image_input, training=False)
    x = GlobalAveragePooling2D()(x)

    # --- Branch 2: Numerical Input ---
    numeric_input = tf.keras.Input(shape=(num_features,), name='numeric_input')
    y = tf.keras.layers.Dense(32, activation='relu')(numeric_input)
    y = BatchNormalization()(y)

    # --- Combine Both Branches ---
    combined = Concatenate()([x, y])

    # --- Your existing Regression Head ---
    z = tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(combined)
    z = BatchNormalization()(z)
    z = Dropout(0.5)(z)

    z = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(z)
    z = BatchNormalization()(z)
    z = Dropout(0.5)(z)

    outputs = Dense(1, activation='linear', name='regression_output')(z)

    model = tf.keras.Model(inputs=[image_input, numeric_input], outputs=outputs)
    return model, base_model

# Create the model, passing the number of numerical columns
model, base_model = create_multi_input_model(num_features=len(num_cols), freeze_base=True)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='huber',
    metrics=['mean_absolute_error', 'mean_squared_error']
)

# %%
#training the model with call backs
print("\nTraining model...")

# Create callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        'best_model.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# Phase 1: Train with frozen base
print("\n" + "="*60)
print("PHASE 1: Training with frozen EfficientNet base")
print("="*60)

# FIXED: Added steps_per_epoch and validation_steps
history_phase1 = model.fit(
    train_generator_multi,
    steps_per_epoch=len(train_df) // BATCH_SIZE,
    validation_data=val_generator_multi,
    validation_steps=len(test_df) // BATCH_SIZE,
    epochs=200,
    callbacks=callbacks,
    verbose=1
)



# %% [markdown]
# ### Now we fine tune the above model after unfreezing the base model 

# %%
# Phase 2: Fine-tune with unfrozen base
print("\n" + "="*60)
print("PHASE 2: Fine-tuning with unfrozen base")
print("="*60)

# Unfreeze the base model
base_model.trainable = True

# Freeze first 200 layers (keep low-level features frozen)
for layer in base_model.layers[:200]:
    layer.trainable = False

print(f"Trainable layers: {sum([1 for layer in model.layers if layer.trainable])}")
# 4. Recompile with a much lower learning rate so we don't wreck the pre-trained weights
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='huber',
    metrics=['mean_absolute_error', 'mean_squared_error']
)

# 5. Train with steps_per_epoch applied to the custom multi-input wrapper
history_phase2 = model.fit(
    train_generator_multi,
    steps_per_epoch=len(train_df) // BATCH_SIZE,       # REQUIRED for custom wrapper
    validation_data=val_generator_multi,
    validation_steps=len(test_df) // BATCH_SIZE,       # REQUIRED for custom wrapper
    epochs=30,
    callbacks=callbacks,
    verbose=1
)

# %%
import math
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

print("\n" + "="*60)
print("EVALUATION & PREDICTION")
print("="*60)

# 1. Reset the base generator so it perfectly aligns with test_df
base_val_gen.reset()

# 2. Calculate exact steps
val_steps = math.ceil(len(test_df) / BATCH_SIZE)

# 3. Predict!
print("Generating predictions...")
y_pred = model.predict(val_generator_multi, steps=val_steps, verbose=1)

# 4. Truncate in case the generator padded the last batch
y_pred = y_pred[:len(test_df)].flatten()
y_true = test_df[target_col].values

# (OPTIONAL) If you DID scale your herbage_mass earlier with a target_scaler, 
# uncomment the two lines below:
# y_pred = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
# y_true = target_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()

# 5. Calculate Metrics
r2 = r2_score(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)
residuals = y_true - y_pred

print(f"\nFinal Model Performance:")
print(f"R² Score: {r2:.4f}")
print(f"RMSE:     {rmse:.2f}")
print(f"MAE:      {mae:.2f}")

# %%
import matplotlib.pyplot as plt

# 1. Safely combine training histories
combined_history = {}
for key in history_phase1.history.keys():
    combined_history[key] = history_phase1.history[key] + history_phase2.history[key]

# 2. Find the exact epoch where fine-tuning started
finetune_start = len(history_phase1.history['loss'])

# 3. Handle Keras metric naming variations
mae_key = 'mean_absolute_error' if 'mean_absolute_error' in combined_history else 'mae'
val_mae_key = f'val_{mae_key}'

# Create comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# --- Top Left: Loss Curve (Huber) ---
axes[0, 0].plot(combined_history['loss'], label='Train Loss', linewidth=2)
axes[0, 0].plot(combined_history['val_loss'], label='Val Loss', linewidth=2)
axes[0, 0].axvline(x=finetune_start, color='red', linestyle='--', alpha=0.5, label='Fine-tuning Phase Starts')
axes[0, 0].set_xlabel('Epoch', fontsize=12)
axes[0, 0].set_ylabel('Huber Loss', fontsize=12)
axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# --- Top Right: MAE Curve ---
axes[0, 1].plot(combined_history[mae_key], label='Train MAE', linewidth=2)
axes[0, 1].plot(combined_history[val_mae_key], label='Val MAE', linewidth=2)
axes[0, 1].axvline(x=finetune_start, color='red', linestyle='--', alpha=0.5, label='Fine-tuning Phase Starts')
axes[0, 1].set_xlabel('Epoch', fontsize=12)
axes[0, 1].set_ylabel('Mean Absolute Error', fontsize=12)
axes[0, 1].set_title('Training and Validation MAE', fontsize=14, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# --- Bottom Left: Prediction vs Actual (Parity Plot) ---
axes[1, 0].scatter(y_true, y_pred, alpha=0.6, s=50, edgecolors='k')
max_val = max(max(y_true), max(y_pred))
min_val = min(min(y_true), min(y_pred))
axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Perfect Prediction')
axes[1, 0].set_xlabel('Actual Herbage Mass', fontsize=12)
axes[1, 0].set_ylabel('Predicted Herbage Mass', fontsize=12)
axes[1, 0].set_title(f'Predictions vs Actual\nR² = {r2:.3f} | RMSE = {rmse:.2f}', fontsize=14, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# --- Bottom Right: Residual Plot ---
axes[1, 1].scatter(y_pred, residuals, alpha=0.6, s=50, edgecolors='k')
axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Predicted Herbage Mass', fontsize=12)
axes[1, 1].set_ylabel('Residuals (Error)', fontsize=12)
axes[1, 1].set_title('Residual Plot', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
from sklearn.ensemble import RandomForestRegressor

print("Running Tabular Sanity Check...")
# Train only on the scaled numerical columns
rf = RandomForestRegressor(n_estimators=10000, random_state=42)
rf.fit(train_df[num_cols], train_df[target_col])

# Predict and evaluate
rf_preds = rf.predict(test_df[num_cols])
rf_r2 = r2_score(test_df[target_col], rf_preds)

print(f"Random Forest R² (Numbers Only): {rf_r2:.4f}")

# Feature Importance
importances = pd.Series(rf.feature_importances_, index=num_cols).sort_values(ascending=False)
print("\nTop 3 Most Important Variables:")
print(importances.head(3))


