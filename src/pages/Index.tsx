import Navbar from "@/components/Navbar";
import { Button } from "@/components/ui/button";
import { ArrowRight, Sparkles, Zap, Shield } from "lucide-react";
import { useNavigate } from "react-router-dom";

const Index = () => {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      
      {/* Hero Section */}
      <section className="relative pt-32 pb-20 px-6 min-h-screen flex items-center">
        {/* Video Background */}
        <video
          autoPlay
          loop
          muted
          playsInline
          className="absolute inset-0 w-full h-full object-cover opacity-60"
        >
          <source src="/videos/deepfake.mp4" type="video/mp4" />
        </video>
        
        {/* Content */}
        <div className="container mx-0 max-w-6xl relative z-10 pl-0">
          <div className="text-left space-y-8 max-w-3xl">
            {/* Badge */}
            <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-primary/10 border border-primary/20">
              <Sparkles className="h-4 w-4 text-primary" />
              <span className="text-sm font-medium text-foreground">
                Launching something amazing
              </span>
            </div>

            {/* Main Heading */}
            <h1 className="text-5xl md:text-7xl font-bold text-foreground leading-tight">
              <span className="block bg-gradient-primary bg-clip-text text-transparent">
                 Because Truth  Matters.
              </span>
            </h1>

            {/* Subheading */}
            <p className="text-xl text-muted-foreground leading-relaxed">
             upload video here to check now.
            </p>

            {/* CTA Button */}
            <div className="pt-4">
              <Button
                size="lg"
                className="bg-gradient-primary hover:opacity-90 transition-all duration-300 shadow-soft group"
                onClick={() => navigate("/upload")}
              >
                Check Now
                <ArrowRight className="ml-2 h-4 w-4 group-hover:translate-x-1 transition-transform" />
              </Button>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="py-20 px-6">
        <div className="container mx-auto max-w-6xl">
          <div className="grid md:grid-cols-3 gap-8">
            {/* Feature 1 */}
            <div className="p-8 rounded-2xl bg-card border border-border hover:shadow-soft transition-all duration-300 group">
              <div className="w-12 h-12 rounded-xl bg-gradient-primary flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
                <Zap className="h-6 w-6 text-white" />
              </div>
              <h3 className="text-xl font-semibold text-foreground mb-3">
                Lightning Fast
              </h3>
              <p className="text-muted-foreground leading-relaxed">
                Built for speed and performance. Experience seamless interactions that keep your users engaged.
              </p>
            </div>

            {/* Feature 2 */}
            <div className="p-8 rounded-2xl bg-card border border-border hover:shadow-soft transition-all duration-300 group">
              <div className="w-12 h-12 rounded-xl bg-gradient-primary flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
                <Shield className="h-6 w-6 text-white" />
              </div>
              <h3 className="text-xl font-semibold text-foreground mb-3">
                Secure by Default
              </h3>
              <p className="text-muted-foreground leading-relaxed">
                Enterprise-grade security built into every layer. Your data is protected with the latest protocols.
              </p>
            </div>

            {/* Feature 3 */}
            <div className="p-8 rounded-2xl bg-card border border-border hover:shadow-soft transition-all duration-300 group">
              <div className="w-12 h-12 rounded-xl bg-gradient-primary flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
                <Sparkles className="h-6 w-6 text-white" />
              </div>
              <h3 className="text-xl font-semibold text-foreground mb-3">
                Beautiful Design
              </h3>
              <p className="text-muted-foreground leading-relaxed">
                Stunning interfaces that users love. Modern design principles meet intuitive functionality.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};

export default Index;
