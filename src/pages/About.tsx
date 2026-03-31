import React from "react";
import Navbar from "@/components/Navbar";
import { Button } from "@/components/ui/button";
import { useNavigate } from "react-router-dom";

const About: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      <Navbar />
      <div className="pt-24 pb-12 px-4">
        <div className="container mx-auto max-w-4xl">
          {/* Header section with title and button */}
          <div className="flex justify-between items-center mb-8">
            <h1 className="text-3xl md:text-4xl font-bold text-gray-100">
              About Our Team
            </h1>
            <Button 
              variant="outline" 
              onClick={() => navigate("/")}
              className="bg-gray-800 border-gray-600 text-gray-200 hover:bg-gray-700"
            >
              Home
            </Button>
          </div>
          
          <div className="bg-gray-800/80 backdrop-blur-sm rounded-3xl shadow-2xl border border-gray-700 p-8 md:p-12">
            <div className="prose prose-invert max-w-none text-lg text-gray-300">
              <p className="mb-6 leading-relaxed">
                The Deepfake Detection Model was developed by a multidisciplinary team of researchers, data scientists, and AI engineers focused on combating synthetic media misuse. Inspired by the FaceForensics++ and Deepfake Detection Challenge (DFDC) initiatives, the team designed an advanced system capable of identifying AI-generated images and videos with high accuracy.
              </p>
              
              <p className="mb-6 leading-relaxed">
                The project combines deep learning, computer vision, and digital forensics to analyze facial inconsistencies, lighting artifacts, and motion patterns that reveal manipulations. Using large datasets of both real and fake media, the model was trained on state-of-the-art neural networks such as XceptionNet and ResNet, ensuring robust detection across multiple types of deepfakes.
              </p>
              
              <p className="mb-6 leading-relaxed">
                This work builds on the contributions of leading research groups from institutions such as Technical University of Munich, Meta AI (Facebook), and the global DFDC Kaggle community. Their pioneering datasets and open challenges laid the foundation for modern deepfake-detection research.
              </p>
              
              <p className="leading-relaxed">
                Ultimately, the team's mission is to promote trust and authenticity in digital media, empowering individuals, organizations, and governments to distinguish real content from manipulated media.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default About;