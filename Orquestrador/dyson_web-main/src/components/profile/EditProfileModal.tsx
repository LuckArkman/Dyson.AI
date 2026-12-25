import React, { useState } from 'react';
import { X, Save, User, AtSign, Tag } from 'lucide-react';
import { motion } from 'motion/react';
import { UserProfileData, profileService } from '../../services/ProfileService';
import { useAuth } from '../../contexts/AuthContext';

interface EditProfileModalProps {
  user: UserProfileData;
  onClose: () => void;
  onSaveSuccess: () => void;
}

export function EditProfileModal({ user, onClose, onSaveSuccess }: EditProfileModalProps) {
  const { checkAuth } = useAuth();
  const [formData, setFormData] = useState({
    personalName: user.personalName || '',
    userName: user.userName || '',
    nickname: user.nickname || '',
  });
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setFormData((prev) => ({ ...prev, [e.target.name]: e.target.value }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setIsLoading(true);

    try {
      const success = await profileService.updateMe(formData);
      if (success) {
        await checkAuth(); // Refresh the AuthContext
        onSaveSuccess();
      } else {
        setError('Falha ao atualizar perfil. Tente novamente.');
      }
    } catch (err) {
      setError('Ocorreu um erro ao atualizar os dados.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm">
      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.95 }}
        className="w-full max-w-md bg-[#0a0a0a] border border-white/10 rounded-2xl overflow-hidden shadow-2xl"
      >
        <div className="flex items-center justify-between p-4 border-b border-white/5 bg-white/[0.02]">
          <h2 className="text-lg font-medium text-white">Editar Perfil</h2>
          <button
            onClick={onClose}
            className="p-1.5 text-zinc-400 hover:text-white rounded-md hover:bg-white/10 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4">
          {error && (
            <div className="p-3 text-sm text-red-400 bg-red-400/10 border border-red-400/20 rounded-lg">
              {error}
            </div>
          )}

          <div className="space-y-1.5">
            <label className="text-sm font-medium text-zinc-300 flex items-center gap-2">
              <User className="w-4 h-4 text-metallic-blue" /> Nome Completo
            </label>
            <input
              type="text"
              name="personalName"
              value={formData.personalName}
              onChange={handleChange}
              className="w-full px-4 py-2 bg-black/50 border border-white/10 rounded-xl focus:border-metallic-blue/50 focus:ring-1 focus:ring-metallic-blue/50 outline-none transition-all text-white"
              required
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-sm font-medium text-zinc-300 flex items-center gap-2">
              <AtSign className="w-4 h-4 text-metallic-blue" /> Username
            </label>
            <input
              type="text"
              name="userName"
              value={formData.userName}
              onChange={handleChange}
              className="w-full px-4 py-2 bg-black/50 border border-white/10 rounded-xl focus:border-metallic-blue/50 focus:ring-1 focus:ring-metallic-blue/50 outline-none transition-all text-white"
              required
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-sm font-medium text-zinc-300 flex items-center gap-2">
              <Tag className="w-4 h-4 text-metallic-blue" /> Nickname
            </label>
            <input
              type="text"
              name="nickname"
              value={formData.nickname}
              onChange={handleChange}
              className="w-full px-4 py-2 bg-black/50 border border-white/10 rounded-xl focus:border-metallic-blue/50 focus:ring-1 focus:ring-metallic-blue/50 outline-none transition-all text-white"
            />
          </div>
          
          <div className="space-y-1.5 opacity-50 cursor-not-allowed">
             <label className="text-sm font-medium text-zinc-300">Email</label>
             <input
               type="text"
               value={user.email}
               disabled
               className="w-full px-4 py-2 bg-white/5 border border-white/10 rounded-xl text-zinc-400 cursor-not-allowed"
             />
          </div>

          <div className="pt-4 flex justify-end gap-3">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-sm font-medium text-zinc-300 hover:text-white transition-colors"
            >
              Cancelar
            </button>
            <button
              type="submit"
              disabled={isLoading}
              className="px-4 py-2 text-sm font-medium bg-metallic-blue text-black rounded-lg hover:bg-metallic-blue/90 transition-colors flex items-center gap-2 disabled:opacity-50"
            >
              {isLoading ? (
                <div className="w-4 h-4 border-2 border-black/30 border-t-black rounded-full animate-spin" />
              ) : (
                <Save className="w-4 h-4" />
              )}
              {isLoading ? 'Salvando...' : 'Salvar Alterações'}
            </button>
          </div>
        </form>
      </motion.div>
    </div>
  );
}
