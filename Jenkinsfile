// Jenkins CI/CD pipeline for the flight price API.
// Runs on every push to main: installs dependencies, checks the code,
// builds the Docker image, and deploys to Kubernetes.
pipeline {
    agent any

    environment {
        IMAGE_NAME = "YOUR_DOCKERHUB_USER/voyage-api"
        IMAGE_TAG  = "${BUILD_NUMBER}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install dependencies') {
            steps {
                sh 'pip install --no-cache-dir -r requirements.txt'
            }
        }

        stage('Check API code') {
            steps {
                // Confirm the API file compiles before building the image
                sh 'python -m py_compile api/app.py'
            }
        }

        stage('Check model files') {
            steps {
                // Confirm the saved model loads and predicts before it ships
                sh '''
                python -c "
import joblib, pandas as pd
m = joblib.load('flight_price_model.joblib')
cols = joblib.load('model_columns.joblib')
row = pd.DataFrame(0, index=[0], columns=cols)
row['distance'] = 500
row['from_Recife (PE)'] = 1
row['to_Florianopolis (SC)'] = 1
row['flightType_premium'] = 1
row['agency_Rainbow'] = 1
price = m.predict(row)[0]
assert 0 < price < 5000, f'Unexpected prediction: {price}'
print('Model check passed:', round(price, 2))
"
                '''
            }
        }

        stage('Build Docker image') {
            steps {
                sh 'docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -t ${IMAGE_NAME}:latest .'
            }
        }

        stage('Push image') {
            steps {
                withCredentials([usernamePassword(credentialsId: 'dockerhub-creds',
                                                  usernameVariable: 'DOCKER_USER',
                                                  passwordVariable: 'DOCKER_PASS')]) {
                    sh 'echo $DOCKER_PASS | docker login -u $DOCKER_USER --password-stdin'
                    sh 'docker push ${IMAGE_NAME}:${IMAGE_TAG}'
                    sh 'docker push ${IMAGE_NAME}:latest'
                }
            }
        }

        stage('Deploy to Kubernetes') {
            steps {
                // Point the deployment at the new image, then wait for the rollout
                sh 'sed -i "s|YOUR_DOCKERHUB_USER/voyage-api:latest|${IMAGE_NAME}:${IMAGE_TAG}|" k8s/deployment.yml'
                sh 'kubectl apply -f k8s/deployment.yml'
                sh 'kubectl rollout status deployment/voyage-api --timeout=120s'
            }
        }
    }

    post {
        success {
            echo "Deployed ${IMAGE_NAME}:${IMAGE_TAG}"
        }
        failure {
            echo 'Pipeline failed. Check the stage logs above.'
        }
    }
}
