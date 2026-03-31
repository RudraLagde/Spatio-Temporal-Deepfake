import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000, // 2 minutes timeout for video processing
});

export interface DetectionResult {
  result: 'real' | 'fake';
  confidence: number;
  details?: {
    [key: string]: any;
  };
}

export const uploadVideoForDetection = async (file: File): Promise<DetectionResult> => {
  const formData = new FormData();
  formData.append('video', file);

  const response = await api.post('/api/detect-deepfake', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (progressEvent.total) {
        const progress = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        console.log(`Upload progress: ${progress}%`);
      }
    },
  });

  return response.data;
};

export default api;