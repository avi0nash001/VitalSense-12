import { useEffect } from 'react';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { PageHeader } from '../components/ui/Primitives';
import { VoiceAssistantPanel } from '../components/voice/VoiceAssistantPanel';

export function VoiceAssistantPage() {
  useEffect(() => {
    // Ensure any floating voice drawer instance is closed when entering the dedicated page
    // so only one VoiceAssistantPanel owns microphone & Gemini Live WebSocket lifecycle.
    window.dispatchEvent(new CustomEvent('vitalsense:close-voice'));
  }, []);

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      <PageHeader
        kicker="Multilingual Voice Assistant"
        title="Talk to VitalSense"
        description="Have a calm, natural voice or text conversation about your heart rate, SpO₂, sleep, steps, baselines, and alerts—automatically in your language."
      />

      <ErrorBoundary>
        <VoiceAssistantPanel />
      </ErrorBoundary>
    </div>
  );
}
