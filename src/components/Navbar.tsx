import { UserCircle, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useNavigate } from "react-router-dom";

const Navbar = () => {
  const navigate = useNavigate();

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 bg-transparent">
      <div className="container mx-auto px-6 py-4">
        <div className="flex items-center justify-between">
          {/* Logo */}
          <div 
            className="flex items-center cursor-pointer"
            onClick={() => navigate("/")}
          >
            <span className="text-2xl font-bold bg-gradient-primary bg-clip-text text-transparent hover:opacity-80 transition-opacity">
              deepfake
            </span>
          </div>

          {/* Navigation Links */}
          <div className="hidden md:flex items-center gap-8">
            <button
              onClick={() => navigate("/upload")}
              className="text-foreground/80 hover:text-foreground transition-colors duration-300 cursor-pointer"
            >
              Upload
            </button>
            <button
              onClick={() => navigate("/feedback")}
              className="text-foreground/80 hover:text-foreground transition-colors duration-300 cursor-pointer"
            >
              Feedback
            </button>
            <button
              onClick={() => navigate("/about")}
              className="text-foreground/80 hover:text-foreground transition-colors duration-300 cursor-pointer"
            >
              About
            </button>
            
          </div>

          {/* Account Icon */}
          <Button
            variant="ghost"
            size="icon"
            className="hover:bg-primary/10 transition-all duration-300"
            onClick={() => navigate("/account")}
          >
            <UserCircle className="h-6 w-6 text-foreground" />
          </Button>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
