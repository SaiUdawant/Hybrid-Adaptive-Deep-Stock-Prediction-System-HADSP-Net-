# 🧠 Stock Price Prediction App with Sentiment (Streamlit)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import MinMaxScaler

# Initialize session state for authentication
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

# Page setup
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="centered")

# Simple authentication function
def authenticate(username, password):
    # In a real application, you would check credentials against a database
    # For this demo, we'll use a simple hardcoded check
    valid_users = {
        "admin": "password123",
        "user": "stockpredict",
        "demo": "demo123"
    }
    return username in valid_users and valid_users[username] == password

# Login page
if not st.session_state.authenticated:
    st.title("🔒 Login to Stock Price Predictor")
    st.write("Please enter your credentials to access the application.")
    
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit_button = st.form_submit_button("Login")
        
        if submit_button:
            if authenticate(username, password):
                st.session_state.authenticated = True
                st.session_state.username = username
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password. Please try again.")
    
    st.info("Demo credentials: admin/password123, user/stockpredict, demo/demo123")
else:
    # Main application (authenticated)
    st.title("📊 Stock Price Prediction using LSTM + Sentiment")
    st.write(f"Welcome, {st.session_state.username}! Upload your stock data (CSV) and predict future prices using a hybrid AI model.")
    
    # Add logout button in sidebar
    with st.sidebar:
        st.write(f"👤 Logged in as: {st.session_state.username}")
        if st.button("Logout"):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.rerun()

    # Add tabs for better organization
    tab1, tab2 = st.tabs(["📈 Predict", "⚙️ Train Model"])

    with tab1:
        # --- Upload CSV ---
        uploaded_file = st.file_uploader("Upload your stock CSV file", type=["csv"])
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
            st.write("### Uploaded Data Preview:")
            st.dataframe(data.head())

            # --- Preprocess Data ---
            numeric_cols = data.select_dtypes(include=np.number).columns
            if len(numeric_cols) > 0:
                price_column = st.selectbox("Select price column for prediction", numeric_cols, index=0)
                st.write(f"Using column: **{price_column}** for prediction")
                prices = data[[price_column]].dropna()

                # Scale data
                scaler = MinMaxScaler(feature_range=(0, 1))
                scaled_data = scaler.fit_transform(prices)

                # --- Prepare Sliding Windows (60 days) ---
                WINDOW_SIZE = 60
                X = []
                for i in range(WINDOW_SIZE, len(scaled_data)):
                    X.append(scaled_data[i - WINDOW_SIZE:i, 0])
                X = np.array(X)
                X = np.reshape(X, (X.shape[0], X.shape[1], 1))

                # Simulate random sentiment values
                sentiment = np.random.rand(len(X), 1)

                # --- Load Model ---
                tensorflow_imported = False
                tf = None
                try:
                    import tensorflow as tf
                    tensorflow_imported = True
                except ImportError:
                    st.warning("TensorFlow not available. Please install TensorFlow to use model prediction features.")
                
                if tensorflow_imported and tf is not None:
                    try:
                        # Check if model file exists
                        if os.path.exists("stock_model.h5"):
                            model = tf.keras.models.load_model("stock_model.h5")
                            st.success("✅ Model loaded successfully!")

                            # --- Predict Prices ---
                            if st.button("Predict Stock Prices"):
                                with st.spinner("Predicting..."):
                                    predictions = model.predict([X, sentiment])
                                    predicted_prices = scaler.inverse_transform(predictions)

                                    # --- Plot Results ---
                                    st.write("### 📉 Predicted Stock Prices:")
                                    fig, ax = plt.subplots(figsize=(10, 6))
                                    # Convert to list to avoid plotting issues
                                    actual_prices = prices.iloc[-len(predicted_prices):, 0].tolist()
                                    predicted_prices_list = predicted_prices.flatten().tolist()
                                    ax.plot(list(range(len(actual_prices))), actual_prices, label="Actual Price", marker='o')
                                    ax.plot(list(range(len(predicted_prices_list))), predicted_prices_list, label="Predicted Price", marker='x')
                                    ax.set_xlabel("Time")
                                    ax.set_ylabel("Price")
                                    ax.legend()
                                    ax.grid(True)
                                    st.pyplot(fig)

                                    # Display prediction statistics
                                    st.write("### 📊 Prediction Statistics:")
                                    mse = np.mean((np.array(actual_prices) - np.array(predicted_prices_list)) ** 2)
                                    mae = np.mean(np.abs(np.array(actual_prices) - np.array(predicted_prices_list)))
                                    rmse = np.sqrt(mse)
                                    st.write(f"Root Mean Squared Error: {rmse:.2f}")
                                    st.write(f"Mean Absolute Error: {mae:.2f}")
                        else:
                            st.warning("No trained model found. Please train a model in the 'Train Model' tab.")
                    except Exception as e:
                        st.error(f"Error loading or predicting with model: {str(e)}")
            else:
                st.warning("No numeric columns found in the CSV file.")
        else:
            st.info("Please upload a CSV file to start.")

    with tab2:
        st.write("### Train a New Model")
        st.write("Upload your stock data to train a new prediction model.")
        
        tensorflow_imported = False
        tf = None
        try:
            import tensorflow as tf
            tensorflow_imported = True
        except ImportError:
            st.warning("TensorFlow not available. Please install TensorFlow to use model training features.")
        
        if tensorflow_imported and tf is not None:
            train_file = st.file_uploader("Upload your training CSV file", type=["csv"], key="train")
            if train_file is not None:
                train_data = pd.read_csv(train_file)
                st.write("### Training Data Preview:")
                st.dataframe(train_data.head())
                
                numeric_cols = train_data.select_dtypes(include=np.number).columns
                if len(numeric_cols) > 0:
                    train_price_column = st.selectbox("Select price column for training", numeric_cols, index=0, key="train_col")
                    st.write(f"Using column: **{train_price_column}** for training")
                    
                    if st.button("Train Model"):
                        with st.spinner("Training model... this may take a few minutes"):
                            try:
                                # Preprocess training data first to get X shape
                                prices = train_data[[train_price_column]].dropna()
                                scaler = MinMaxScaler(feature_range=(0, 1))
                                scaled_data = scaler.fit_transform(prices)
                                
                                # Prepare sliding windows
                                WINDOW_SIZE = 60
                                X_train_temp, y_train_temp = [], []
                                for i in range(WINDOW_SIZE, len(scaled_data)):
                                    X_train_temp.append(scaled_data[i - WINDOW_SIZE:i, 0])
                                    y_train_temp.append(scaled_data[i, 0])
                                X_train_temp, y_train_temp = np.array(X_train_temp), np.array(y_train_temp)
                                X_train_temp = np.reshape(X_train_temp, (X_train_temp.shape[0], X_train_temp.shape[1], 1))
                                
                                # Build model using TensorFlow's layers (matching notebook implementation)
                                input_price = tf.keras.layers.Input(shape=(X_train_temp.shape[1], 1), name='price_input')
                                lstm_out = tf.keras.layers.LSTM(64, return_sequences=False, name='lstm')(input_price)
                                lstm_out = tf.keras.layers.Dropout(0.2, name='dropout')(lstm_out)
                                
                                input_sentiment = tf.keras.layers.Input(shape=(1,), name='sentiment_input')
                                merged = tf.keras.layers.Concatenate(name='concatenate')([lstm_out, input_sentiment])
                                dense1 = tf.keras.layers.Dense(32, activation='relu', name='dense1')(merged)
                                output = tf.keras.layers.Dense(1, name='output')(dense1)
                                
                                model = tf.keras.models.Model(inputs=[input_price, input_sentiment], outputs=output, name='stock_prediction_model')
                                model.compile(optimizer='adam', loss='mean_squared_error')
                                
                                # Display model architecture
                                st.write("### Model Architecture:")
                                st.text(model.summary())
                                
                                # Simulate sentiment data
                                sentiment_train_temp = np.random.rand(len(X_train_temp), 1)
                                
                                # Split data
                                split = int(0.8 * len(X_train_temp))
                                X_train, X_test = X_train_temp[:split], X_train_temp[split:]
                                y_train, y_test = y_train_temp[:split], y_train_temp[split:]
                                sentiment_train, sentiment_test = sentiment_train_temp[:split], sentiment_train_temp[split:]
                                
                                # Train model
                                history = model.fit(
                                    [X_train, sentiment_train], y_train,
                                    validation_data=([X_test, sentiment_test], y_test),
                                    epochs=10, batch_size=32, verbose=1
                                )
                                
                                # Save model
                                model.save("stock_model.h5")
                                st.success("✅ Model trained and saved successfully!")
                                
                                # Plot training history
                                st.write("### Training History:")
                                fig, ax = plt.subplots()
                                ax.plot(history.history['loss'], label='Training Loss')
                                ax.plot(history.history['val_loss'], label='Validation Loss')
                                ax.set_xlabel('Epoch')
                                ax.set_ylabel('Loss')
                                ax.legend()
                                st.pyplot(fig)
                                
                            except Exception as e:
                                st.error(f"Error during training: {str(e)}")
                else:
                    st.warning("No numeric columns found in the training CSV file.")
            else:
                st.info("Please upload a CSV file to train a model.")
            
        # Option to download a sample dataset
        st.write("### Download Sample Dataset")
        st.write("Download a sample stock dataset to try the application:")
        sample_data = pd.DataFrame({
            'Date': pd.date_range('2020-01-01', periods=100),
            'Price': np.random.rand(100) * 100 + 150,  # Random prices between 150-250
            'Volume': np.random.rand(100) * 1000000  # Random volume data
        })
        csv = sample_data.to_csv(index=False)
        st.download_button(
            label="Download Sample Data",
            data=csv,
            file_name='sample_stock_data.csv',
            mime='text/csv'
        )

    st.markdown("---")
    st.caption("Developed for IPR & EDP Project © 2025")