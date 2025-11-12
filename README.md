# 🔍 Suspect Detection AI

A real-time suspect detection system that analyzes video frames for suspicious objects and activities using computer vision and natural language processing.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │    FastAPI      │    │    SQLite       │
│   Frontend      │◄──►│    Backend      │◄──►│   Database      │
│                 │    │                 │    │                 │
│ • Webcam Input  │    │ • YOLOv8        │    │ • Flagged       │
│ • Live Feed     │    │ • BLIP Caption  │    │   Events        │
│ • Event Review  │    │ • Keyword Match │    │ • Thumbnails    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Components

- **Frontend (Streamlit)**: Web interface with webcam access and real-time monitoring
- **Backend (FastAPI)**: REST API with ML pipeline orchestration
- **Detection Pipeline**: YOLOv8 object detection + BLIP image captioning + fuzzy keyword matching
- **Database**: SQLite for storing flagged events and metadata
- **Storage**: Local filesystem for thumbnail storage

## 🚀 Quick Start

### Docker Compose (Recommended)

```bash
# Clone and setup
git clone <repository>
cd suspect-detection-ai

# Start all services
docker-compose up --build

# Access the application
# Frontend: http://localhost:8501
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Local Development

```bash
# Setup environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Setup configuration
cp .env.example .env
mkdir -p data/flags

# Start backend
cd app
python main.py

# Start frontend (in another terminal)
streamlit run streamlit_app.py
```

## 📋 Features

### Core Functionality
- ✅ Real-time webcam frame capture
- ✅ Object detection using YOLOv8
- ✅ Image captioning using BLIP
- ✅ Configurable keyword matching (fuzzy + exact)
- ✅ Automatic flagging and storage
- ✅ Human-in-the-loop review system
- ✅ REST API with comprehensive endpoints

### Detection Keywords
Default suspicious keywords:
- `weapon`, `gun`, `knife`, `sword`
- `rifle`, `pistol`, `handgun`, `blade`

### Configuration Options
- **Frame Rate**: Capture frequency (1-30 fps)
- **Detection Confidence**: YOLOv8 threshold (0.1-1.0)
- **Consecutive Frames**: Required for persistent detection
- **Keywords**: Customizable suspicious terms
- **Retention Policy**: Default 30 days

## 🔧 API Endpoints

### Health Check
```http
GET /health
```

### Stream Frame Analysis
```http
POST /api/stream-frame
Content-Type: application/json

{
  "frame_data": "base64_encoded_image",
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### Get Flagged Events
```http
GET /api/flagged?limit=50&acknowledged=false
```

### Acknowledge Event
```http
POST /api/acknowledge/{event_id}
```

## 🧪 Testing

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Lint and format
make lint
make format

# Demo script
make demo  # Sends suspicious content
make demo-normal  # Sends normal content
```

### Test Coverage
- ✅ 5+ matcher unit tests (exact, fuzzy, case-insensitive, multiple keywords)
- ✅ 2+ pipeline smoke tests (frame decoding, analysis workflow)
- ✅ Mocked ML components for fast testing

## 🔒 Privacy & Legal Considerations

### Data Privacy
- **Consent Required**: Obtain explicit consent before video capture
- **Data Minimization**: Only process frames when suspicious content detected
- **Retention Policy**: Default 30-day automatic deletion
- **Local Storage**: No cloud transmission by default
- **Anonymization**: Consider face blurring for privacy protection

### Legal Compliance
- **Jurisdiction**: Comply with local surveillance laws
- **Notification**: Post visible surveillance notices
- **Access Rights**: Provide data access/deletion upon request
- **Human Oversight**: Require human review for all flagged events
- **Audit Trail**: Maintain logs of all system actions

### Recommended Practices
1. **Human-in-the-Loop**: Never take automated action without human review
2. **False Positive Handling**: Implement easy acknowledgment/dismissal
3. **Regular Audits**: Review flagged events for bias and accuracy
4. **Transparency**: Document detection criteria and limitations
5. **Training**: Ensure operators understand system capabilities/limitations

## ☁️ AWS Migration (Optional)

### High-Level Migration Steps

1. **Compute**: Deploy on ECS/EKS or Lambda
2. **Storage**: Replace SQLite with DynamoDB
3. **File Storage**: Use S3 for thumbnails
4. **API Gateway**: Add authentication and rate limiting
5. **Monitoring**: CloudWatch for logs and metrics

### AWS Services Mapping
```
Local Component     →  AWS Service
─────────────────────────────────────
FastAPI Backend     →  ECS/Lambda
SQLite Database     →  DynamoDB
Local File Storage  →  S3
Streamlit Frontend  →  ECS/CloudFront
```

### Environment Variables for AWS
```bash
# Add to .env for AWS deployment
AWS_REGION=us-east-1
S3_BUCKET=suspect-detection-storage
DYNAMODB_TABLE=flagged-events
LAMBDA_FUNCTION=suspect-detector
```

## 📁 Project Structure

```
suspect-detection-ai/
├── app/                    # Backend application
│   ├── main.py            # FastAPI application
│   ├── config.py          # Configuration management
│   ├── models.py          # Database models
│   ├── schemas.py         # Pydantic schemas
│   ├── detector.py        # YOLOv8 object detection
│   ├── captioner.py       # BLIP image captioning
│   ├── matcher.py         # Keyword matching
│   └── pipeline.py        # Detection orchestration
├── tests/                 # Unit tests
│   ├── test_matcher.py    # Matcher tests
│   └── test_pipeline.py   # Pipeline tests
├── demo/                  # Demo scripts
│   └── send_demo_frame.py # API testing script
├── data/                  # Data storage
│   └── flags/            # Flagged thumbnails
├── .github/workflows/     # CI/CD
│   └── ci.yml            # GitHub Actions
├── streamlit_app.py       # Frontend application
├── requirements.txt       # Python dependencies
├── docker-compose.yml     # Multi-service deployment
├── Dockerfile.backend     # Backend container
├── Dockerfile.frontend    # Frontend container
├── Makefile              # Development commands
├── .env.example          # Configuration template
└── README.md             # This file
```

## 🔄 Development Workflow

```bash
# Setup development environment
make dev-setup

# Run tests and checks
make dev-test

# Start services locally
make run-backend    # Terminal 1
make run-frontend   # Terminal 2

# Test with demo
make demo

# Docker development
make docker-up
make docker-logs
make docker-down
```

## 📝 TODOs & Future Enhancements

### Model Downloads
- [ ] Automatic YOLOv8 model download on first run
- [ ] BLIP model caching and optimization
- [ ] Model version management

### Edge Computing
- [ ] TensorFlow Lite integration for mobile deployment
- [ ] ONNX runtime for cross-platform inference
- [ ] WebAssembly for browser-based detection

### Advanced Features
- [ ] Multi-camera support
- [ ] Real-time streaming with WebRTC
- [ ] Advanced analytics dashboard
- [ ] Custom model training pipeline
- [ ] Integration with security systems

### Performance Optimization
- [ ] GPU acceleration support
- [ ] Batch processing optimization
- [ ] Model quantization for speed
- [ ] Caching and memory management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Run `make dev-test`
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Ensure compliance with local laws and regulations before deployment in production environments.

## ⚠️ Disclaimer

This system is designed as a detection aid and should not be used as the sole basis for security decisions. Human oversight and review are required for all flagged events. The system may produce false positives and should be regularly audited for bias and accuracy.