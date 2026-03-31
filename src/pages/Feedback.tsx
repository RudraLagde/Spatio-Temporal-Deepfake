import React, { useState } from "react";
import Navbar from "@/components/Navbar";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useNavigate } from "react-router-dom";
import { MessageCircle, CheckCircle } from "lucide-react";

const Feedback: React.FC = () => {
  const [feedback, setFeedback] = useState("");
  const [isSubmitted, setIsSubmitted] = useState(false);
  const navigate = useNavigate();

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    // In a real app, you would send the feedback to a server here
    console.log("Feedback submitted:", feedback);
    setIsSubmitted(true);
    setTimeout(() => {
      setIsSubmitted(false);
      setFeedback("");
    }, 3000);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      <Navbar />
      <div className="pt-24 pb-12 px-4">
        <div className="container mx-auto max-w-2xl">
          {/* Header section with title and button */}
          <div className="flex justify-between items-center mb-8">
            <h1 className="text-3xl md:text-4xl font-bold text-gray-100">
              Feedback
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
            {isSubmitted ? (
              <div className="text-center py-12">
                <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-green-500/20 mb-6">
                  <CheckCircle className="h-8 w-8 text-green-400" />
                </div>
                <h2 className="text-2xl font-bold text-gray-100 mb-2">Thank You!</h2>
                <p className="text-gray-300">Your feedback has been submitted successfully.</p>
              </div>
            ) : (
              <form onSubmit={handleSubmit}>
                <div className="mb-6">
                  <h2 className="text-xl font-semibold text-gray-100 mb-4">Submit Your Feedback</h2>
                  <Textarea
                    value={feedback}
                    onChange={(e) => setFeedback(e.target.value)}
                    placeholder="Share your thoughts, suggestions, or report an issue..."
                    className="min-h-[200px] bg-gray-700/50 border-gray-600 text-gray-200 placeholder:text-gray-500"
                    required
                  />
                </div>
                <Button 
                  type="submit" 
                  className="w-full bg-primary hover:bg-primary/90 py-6 text-lg"
                >
                  <MessageCircle className="mr-2 h-5 w-5" />
                  Submit Feedback
                </Button>
              </form>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default Feedback;