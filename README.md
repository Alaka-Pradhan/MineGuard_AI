# MineGuard AI - Intelligent Mining Safety System

A comprehensive AI-powered system for assessing and predicting rockfall risks in mining operations using environmental and geological data. The system features an intelligent dashboard for real-time monitoring and risk assessment.

## 🌟 Features

- **Real-time Risk Assessment**: Instant risk evaluation using current environmental and geological data
- **Interactive Dashboard**: User-friendly interface for monitoring and managing assessments
- **Risk Visualization**: Clear visualization of risk levels and contributing factors
- **Historical Data**: Track and review past assessments with detailed reports
- **Responsive Design**: Works seamlessly on both desktop and mobile devices
- **Data Persistence**: Local storage for assessments between sessions

## 🛠️ Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Modern web browser (Chrome, Firefox, Safari, or Edge)

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd SIH
   ```

2. **Create and activate a virtual environment** (recommended):
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install the required packages**:
   ```bash
   pip install -r requirements.txt
   ```

## 🖥️ Usage

1. **Train the model** (first time or when updating data):
   ```bash
   python model.py
   ```
   This will train the model and save it to the `models` directory.

2. **Start the web application**:
   ```bash
   python app.py
   ```
3. **Access the dashboard**:
   Open your web browser and navigate to `http://localhost:5000`

## 📊 Dashboard Features

- **New Assessment**: Create a new risk assessment with detailed parameters
- **Assessment History**: View and manage all previous assessments
- **Risk Analysis**: Visual breakdown of risk factors and their contributions
- **Export Data**: Export assessment data for further analysis
- **Responsive Interface**: Optimized for both desktop and mobile use

## 🛡️ Safety Considerations

- This system is designed to assist in risk assessment but should not be the sole basis for safety decisions.
- Always follow proper safety protocols and consult with qualified professionals.
- Regular model retraining is recommended as new data becomes available.

## 📁 Project Structure

```
SIH/
├── app.py                # Main Flask application
├── config.py             # Configuration settings
├── data_processing.py    # Data preprocessing and feature engineering
├── model.py              # Machine learning model implementation
├── requirements.txt      # Python dependencies
├── static/               # Static files
│   ├── css/             # Stylesheets
│   │   ├── dashboard.css
│   │   └── styles.css
│   └── js/
│       └── dashboard.js  # Dashboard interactivity
├── templates/            # HTML templates
│   ├── base.html        # Base template
│   ├── index.html       # Main dashboard
│   └── components/      # Reusable components
└── README.md            # This file
```

## 🔄 Workflow

1. **Data Collection**: Gather environmental and geological data
2. **Preprocessing**: Clean and prepare the data for analysis
3. **Model Training**: Train the machine learning model with historical data
4. **Prediction**: Generate risk assessments based on input parameters
5. **Visualization**: Display results through an intuitive dashboard
6. **Monitoring**: Track and analyze risk trends over time

## 📊 Data Model

### Assessment Parameters

- **Mine Information**:
  - Mine Name
  - Location
  
- **Environmental Factors**:
  - Rainfall (mm)
  - Vibration levels
  - Slope Angle (degrees)
  
- **Geological Factors**:
  - Rock Type
  - Weather Conditions
  - Time of Day

### Response Format

```json
{
    "prediction": 1,
    "probability": 0.85,
    "confidence": 0.87,
    "alert_level": "high",
    "timestamp": "2023-11-15T14:30:00Z"
}
}
```

## Configuration

Edit `config.py` to modify:
- Model parameters
- File paths
- Alert thresholds
- Feature configurations

## License

[MIT License](LICENSE)

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Contact

For questions or feedback, please contact [Your Email]
