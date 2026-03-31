import { useState, useCallback, useRef } from "react";
import { useNavigate } from "react-router-dom";
import Navbar from "@/components/Navbar";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Video, X, ChevronDown, CheckCircle, AlertCircle } from "lucide-react";
import { useToast } from "@/hooks/use-toast";
import { uploadVideoForDetection } from "@/services/api";

interface Result {
  id: string;
  filename: string;
  status: 'uploading' | 'processing' | 'completed' | 'error';
  result: 'real' | 'fake' | null;
  confidence: number | null;
  timestamp: string;
}

const Upload = () => {
  const [dragActive, setDragActive] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [results, setResults] = useState<Result[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const navigate = useNavigate();
  const { toast } = useToast();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    const droppedFiles = Array.from(e.dataTransfer.files).filter(
      (file) => file.type.startsWith("video/")
    );

    if (droppedFiles.length > 0) {
      // Only allow video files for deepfake detection
      setFiles((prev) => [...prev, ...droppedFiles]);
      toast({
        title: `${droppedFiles.length} video file(s) added`,
        description: "Only video files will be processed for deepfake detection"
      });
    } else {
      toast({
        title: "Invalid file type",
        description: "Please upload video files only for deepfake detection",
        variant: "destructive",
      });
    }
  }, [toast]);

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files;
    if (selectedFiles) {
      const validFiles = Array.from(selectedFiles).filter(
        (file) => file.type.startsWith("video/")
      );

      if (validFiles.length > 0) {
        setFiles((prev) => [...prev, ...validFiles]);
        toast({
          title: `${validFiles.length} video file(s) added`,
          description: "Only video files will be processed for deepfake detection"
        });
      } else {
        toast({
          title: "Invalid file type",
          description: "Please upload video files only for deepfake detection",
          variant: "destructive",
        });
      }
    }
  };

  const removeFile = (index: number) => {
    setFiles((prev) => prev.filter((_, i) => i !== index));
  };

  const handleProcess = async () => {
    if (files.length === 0) {
      toast({
        title: "No files selected",
        description: "Please upload at least one video file for deepfake detection",
        variant: "destructive",
      });
      return;
    }

    setIsProcessing(true);

    // Initialize results
    const initialResults: Result[] = files.map((file, index) => ({
      id: `${index}-${Date.now()}`,
      filename: file.name,
      status: 'uploading',
      result: null,
      confidence: null,
      timestamp: new Date().toISOString()
    }));

    setResults(initialResults);

    // Process each file
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      const resultId = initialResults[i].id;

      try {
        // Update status to uploading
        setResults(prev => prev.map(r =>
          r.id === resultId ? { ...r, status: 'uploading' } : r
        ));

        // Upload and process the video
        const detectionResult = await uploadVideoForDetection(file);

        // Update result
        setResults(prev => prev.map(r =>
          r.id === resultId
            ? {
                ...r,
                status: 'completed',
                result: detectionResult.result,
                confidence: detectionResult.confidence
              }
            : r
        ));
      } catch (error: any) {
        // Update result with error
        setResults(prev => prev.map(r =>
          r.id === resultId
            ? {
                ...r,
                status: 'error',
                result: null,
                confidence: null
              }
            : r
        ));

        const errorMessage = error.response?.data?.message || error.message || 'Unknown error';
        toast({
          title: "Processing Error",
          description: `Error processing ${file.name}: ${errorMessage}`,
          variant: "destructive",
        });
      }
    }

    setIsProcessing(false);
    toast({
      title: "Processing Complete",
      description: "All videos have been analyzed for deepfake detection"
    });
  };

  const processAnother = () => {
    setFiles([]);
    setResults([]);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      <Navbar />
      <div className="container mx-auto px-6 pt-32 max-w-4xl">
        <div className="flex justify-between items-center mb-8">
          <div>
            <h1 className="text-4xl font-bold text-gray-100 mb-2">Deepfake Detection</h1>
            <p className="text-gray-400">Upload videos to detect if they are real or deepfakes</p>
          </div>
          <Button
            variant="outline"
            onClick={() => navigate("/")}
            className="bg-gray-800 border-gray-600 text-gray-200 hover:bg-gray-700"
          >
            Home
          </Button>
        </div>

        <div className="space-y-8">
          {/* Upload Section */}
          {!results.length > 0 && (
            <div
              className={`border-2 border-dashed rounded-2xl p-12 text-center transition-all ${
                dragActive
                  ? "border-primary bg-primary/10"
                  : "border-gray-600 hover:border-primary/50"
              }`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
            >
              <Video className="h-16 w-16 mx-auto mb-4 text-gray-400" />
              <h3 className="text-xl font-semibold text-gray-100 mb-2">
                Upload your video for deepfake analysis
              </h3>
              <div className="flex justify-center mb-2">
                <ChevronDown className="h-6 w-6 text-gray-400 animate-bounce" />
              </div>
              <p className="text-gray-400 mb-6">
                or click the button below to browse
              </p>
              <label htmlFor="file-input">
                <Button
                  type="button"
                  className="bg-primary hover:bg-primary/90"
                  onClick={() => document.getElementById("file-input")?.click()}
                >
                  Upload Video
                </Button>
              </label>
              <input
                id="file-input"
                ref={fileInputRef}
                type="file"
                multiple
                accept="video/*"
                className="hidden"
                onChange={handleFileInput}
              />
              <p className="text-sm text-gray-500 mt-4">
                Supported formats: MP4, MOV, AVI, MKV, WebM
              </p>
            </div>
          )}

          {/* Selected Files */}
          {files.length > 0 && !results.length && (
            <div className="space-y-4">
              <h2 className="text-2xl font-semibold text-gray-100">
                Videos to Analyze ({files.length})
              </h2>
              <div className="space-y-2">
                {files.map((file, index) => (
                  <div
                    key={index}
                    className="flex items-center justify-between bg-gray-700/50 border border-gray-600 rounded-lg p-4"
                  >
                    <div className="flex items-center gap-4">
                      <div className="w-12 h-12 bg-primary/10 rounded flex items-center justify-center">
                        <Video className="h-6 w-6 text-primary" />
                      </div>
                      <div>
                        <p className="font-medium text-gray-100">{file.name}</p>
                        <p className="text-sm text-gray-400">
                          {(file.size / 1024 / 1024).toFixed(2)} MB
                        </p>
                      </div>
                    </div>
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={() => removeFile(index)}
                      className="text-gray-300 hover:bg-gray-600"
                    >
                      <X className="h-4 w-4" />
                    </Button>
                  </div>
                ))}
              </div>
              <Button
                onClick={handleProcess}
                disabled={isProcessing}
                className="w-full bg-primary hover:bg-primary/90"
              >
                {isProcessing ? (
                  <div className="flex items-center">
                    <div className="h-4 w-4 mr-2 animate-spin rounded-full border-2 border-current border-t-transparent"></div>
                    Analyzing Videos...
                  </div>
                ) : (
                  "Analyze Videos for Deepfakes"
                )}
              </Button>
            </div>
          )}

          {/* Results Section */}
          {results.length > 0 && (
            <div className="space-y-6">
              <div className="flex justify-between items-center">
                <h2 className="text-2xl font-semibold text-gray-100">Analysis Results</h2>
                <Button onClick={processAnother} variant="outline" className="border-gray-600 text-gray-200 hover:bg-gray-700">
                  Analyze Another
                </Button>
              </div>

              <div className="grid gap-4">
                {results.map((result) => (
                  <Card key={result.id} className="bg-gray-800/50 border-gray-700">
                    <CardHeader className="pb-2">
                      <div className="flex justify-between items-start">
                        <CardTitle className="text-lg text-gray-100">{result.filename}</CardTitle>
                        {result.status === 'uploading' && (
                          <Badge variant="secondary" className="bg-blue-900/50 text-blue-300">
                            Uploading
                          </Badge>
                        )}
                        {result.status === 'processing' && (
                          <Badge variant="secondary" className="bg-blue-900/50 text-blue-300">
                            Processing
                          </Badge>
                        )}
                        {result.status === 'completed' && result.result && (
                          <Badge
                            variant="secondary"
                            className={result.result === 'real' ? 'bg-green-900/50 text-green-300' : 'bg-red-900/50 text-red-300'}
                          >
                            {result.result.toUpperCase()}
                          </Badge>
                        )}
                        {result.status === 'error' && (
                          <Badge variant="destructive">
                            Error
                          </Badge>
                        )}
                      </div>
                    </CardHeader>
                    <CardContent>
                      {result.status === 'uploading' && (
                        <div className="space-y-2">
                          <div className="flex justify-between text-sm">
                            <span className="text-gray-400">Uploading video...</span>
                            <span className="text-gray-400">Uploading</span>
                          </div>
                          <Progress value={30} className="h-2" />
                        </div>
                      )}

                      {result.status === 'processing' && (
                        <div className="space-y-2">
                          <div className="flex justify-between text-sm">
                            <span className="text-gray-400">Analyzing video for deepfakes...</span>
                            <span className="text-gray-400">Processing</span>
                          </div>
                          <Progress value={60} className="h-2" />
                        </div>
                      )}

                      {result.status === 'completed' && result.result && (
                        <div className="space-y-3">
                          <div className="flex items-center gap-3">
                            {result.result === 'real' ? (
                              <CheckCircle className="h-6 w-6 text-green-400" />
                            ) : (
                              <AlertCircle className="h-6 w-6 text-red-400" />
                            )}
                            <div>
                              <p className="text-lg font-medium">
                                {result.result === 'real'
                                  ? 'Real Video'
                                  : 'Potential Deepfake Detected'}
                              </p>
                              <p className="text-sm text-gray-400">
                                Confidence: {result.confidence! * 100}%
                              </p>
                            </div>
                          </div>

                          <div className="mt-4">
                            <div className="flex justify-between text-sm mb-1">
                              <span className="text-gray-400">Detection Confidence</span>
                              <span className="text-gray-200">{result.confidence! * 100}%</span>
                            </div>
                            <Progress
                              value={result.confidence! * 100}
                              className="h-2"
                              indicator={result.result === 'real' ? 'bg-green-500' : 'bg-red-500'}
                            />
                          </div>
                        </div>
                      )}

                      {result.status === 'error' && (
                        <div className="flex items-center gap-3">
                          <AlertCircle className="h-6 w-6 text-red-400" />
                          <p className="text-red-400">Error occurred during analysis</p>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default Upload;