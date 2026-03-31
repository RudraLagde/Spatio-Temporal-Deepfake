import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { supabase } from "@/integrations/supabase/client";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useToast } from "@/hooks/use-toast";
import Navbar from "@/components/Navbar";
import { User } from "@supabase/supabase-js";
import { ArrowLeft, User as UserIcon, Calendar, IdCard, UserRound, ShieldCheck } from "lucide-react";

interface Profile {
  first_name: string | null;
  middle_name: string | null;
  last_name: string | null;
  date_of_birth: string | null;
  plan: string | null;
}

const Account = () => {
  const [user, setUser] = useState<User | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const navigate = useNavigate();
  const { toast } = useToast();

  useEffect(() => {
    const { data: { subscription } } = supabase.auth.onAuthStateChange((event, session) => {
      setUser(session?.user ?? null);
      if (!session) {
        navigate("/auth");
      }
    });

    supabase.auth.getSession().then(({ data: { session } }) => {
      setUser(session?.user ?? null);
      if (!session) {
        navigate("/auth");
      } else {
        fetchProfile(session.user.id);
      }
    });

    return () => subscription.unsubscribe();
  }, [navigate]);

  const fetchProfile = async (userId: string) => {
    try {
      const { data, error } = await supabase
        .from("profiles")
        .select("*")
        .eq("user_id", userId)
        .maybeSingle();

      if (error) throw error;
      setProfile(data);
    } catch (error: any) {
      toast({
        title: "Error loading profile",
        description: error.message,
        variant: "destructive",
      });
    } finally {
      setLoading(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user || !profile) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from("profiles")
        .update(profile)
        .eq("user_id", user.id);

      if (error) throw error;
      toast({
        title: "Success!",
        description: "Your profile has been updated successfully!"
      });
    } catch (error: any) {
      toast({
        title: "Error updating profile",
        description: error.message,
        variant: "destructive",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleSignOut = async () => {
    await supabase.auth.signOut();
    navigate("/auth");
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
        <Navbar />
        <div className="container mx-auto px-6 pt-32 text-center">
          <div className="animate-pulse flex flex-col items-center justify-center">
            <div className="h-16 w-16 rounded-full bg-primary/20 mb-4"></div>
            <p className="text-gray-300">Loading your account details...</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900">
      <Navbar />

      {/* Hero Section */}
      <section className="relative pt-32 pb-20 px-6">
        {/* Decorative Elements */}
        <div className="absolute top-20 left-10 w-64 h-64 bg-primary/5 rounded-full blur-3xl animate-pulse"></div>
        <div className="absolute bottom-20 right-10 w-64 h-64 bg-accent/5 rounded-full blur-3xl animate-pulse"></div>

        <div className="container mx-auto max-w-4xl relative z-10">
          {/* Header Section */}
          <div className="flex justify-between items-center mb-8">
            <div>
              <div className="w-16 h-16 rounded-full bg-primary/10 p-3 mb-4 flex items-center justify-center">
                <UserIcon className="h-8 w-8 text-primary" />
              </div>
              <h1 className="text-2xl md:text-3xl font-bold text-gray-100 mb-2">
                Account Settings
              </h1>
              <p className="text-gray-400 max-w-md text-sm md:text-base">
                Manage your personal information and account preferences
              </p>
            </div>
            
            {/* Back Button */}
            <Button
              variant="outline"
              onClick={() => navigate("/")}
              className="bg-gray-800/50 backdrop-blur-sm border-gray-600 text-gray-200 hover:bg-gray-700"
            >
              <ArrowLeft className="mr-2 h-4 w-4" />
              Home
            </Button>
          </div>

          <div className="bg-gray-800/80 backdrop-blur-sm border border-gray-700 rounded-2xl p-6 md:p-8">

            {/* Account Form */}
            <form onSubmit={handleSave} className="space-y-6">
              <div className="grid md:grid-cols-2 gap-6">
                {/* User ID (Read-only) */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <IdCard className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="userId" className="text-gray-100 text-sm">User ID</Label>
                  </div>
                  <Input
                    id="userId"
                    value={user?.id || ""}
                    disabled
                    className="bg-gray-700/50 border-gray-600 text-gray-200 text-sm placeholder:text-gray-500"
                  />
                </div>

                {/* Plan (Read-only) */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="plan" className="text-gray-100 text-sm">Account Plan</Label>
                  </div>
                  <Input
                    id="plan"
                    value={profile?.plan || "Free Plan"}
                    disabled
                    className="bg-gray-700/50 border-gray-600 text-gray-200 text-sm placeholder:text-gray-500"
                  />
                </div>

                {/* First Name */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <UserRound className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="firstName" className="text-gray-100 text-sm">First Name</Label>
                  </div>
                  <Input
                    id="firstName"
                    value={profile?.first_name || ""}
                    onChange={(e) => setProfile(prev => prev ? { ...prev, first_name: e.target.value } : null)}
                    className="border-gray-600 focus:border-primary/50 focus:ring-1 focus:ring-primary/30 text-sm text-gray-200 bg-gray-700/30 placeholder:text-gray-500"
                    placeholder="Enter your first name"
                  />
                </div>

                {/* Middle Name */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <UserRound className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="middleName" className="text-gray-100 text-sm">Middle Name</Label>
                  </div>
                  <Input
                    id="middleName"
                    value={profile?.middle_name || ""}
                    onChange={(e) => setProfile(prev => prev ? { ...prev, middle_name: e.target.value } : null)}
                    className="border-gray-600 focus:border-primary/50 focus:ring-1 focus:ring-primary/30 text-sm text-gray-200 bg-gray-700/30 placeholder:text-gray-500"
                    placeholder="Enter your middle name"
                  />
                </div>

                {/* Last Name */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <UserRound className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="lastName" className="text-gray-100 text-sm">Last Name</Label>
                  </div>
                  <Input
                    id="lastName"
                    value={profile?.last_name || ""}
                    onChange={(e) => setProfile(prev => prev ? { ...prev, last_name: e.target.value } : null)}
                    className="border-gray-600 focus:border-primary/50 focus:ring-1 focus:ring-primary/30 text-sm text-gray-200 bg-gray-700/30 placeholder:text-gray-500"
                    placeholder="Enter your last name"
                  />
                </div>

                {/* Date of Birth */}
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <Calendar className="h-4 w-4 text-gray-400" />
                    <Label htmlFor="dob" className="text-gray-100 text-sm">Date of Birth</Label>
                  </div>
                  <Input
                    id="dob"
                    type="date"
                    value={profile?.date_of_birth || ""}
                    onChange={(e) => setProfile(prev => prev ? { ...prev, date_of_birth: e.target.value } : null)}
                    className="border-gray-600 focus:border-primary/50 focus:ring-1 focus:ring-primary/30 text-sm text-gray-200 bg-gray-700/30 placeholder:text-gray-500"
                  />
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex flex-col sm:flex-row gap-4 pt-4">
                <Button
                  type="submit"
                  className="flex-1 bg-primary hover:bg-primary/90 transition-colors"
                  disabled={saving}
                >
                  {saving ? (
                    <div className="flex items-center gap-2">
                      <div className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent"></div>
                      Saving...
                    </div>
                  ) : (
                    <div className="flex items-center gap-2">
                      <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M4 13.5V4a2 2 0 0 1 2-2h8.5L20 7.5V20a2 2 0 0 1-2 2h-5.5"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <path d="M10.42 12.61a2.1 2.1 0 1 1 2.97 2.97L7.95 21 4 22l.99-3.95 5.43-5.44Z"></path>
                      </svg>
                      Save Changes
                    </div>
                  )}
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  onClick={handleSignOut}
                  className="flex-1 border-gray-600 text-gray-200 hover:bg-destructive/10 hover:text-destructive transition-colors"
                >
                  <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"></path>
                    <polyline points="16 17 21 12 16 7"></polyline>
                    <line x1="21" x2="9" y1="12" y2="12"></line>
                  </svg>
                  <span className="ml-2">Sign Out</span>
                </Button>
              </div>
            </form>
          </div>

          {/* Decorative Elements */}
          <div className="absolute -top-4 -right-4 w-24 h-24 rounded-full bg-accent/5 blur-xl"></div>
          <div className="absolute -bottom-4 -left-4 w-32 h-32 rounded-full bg-primary/5 blur-xl"></div>
        </div>
      </section>
    </div>
  );
};

export default Account;