import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Radio, Mic, FileAudio, Square, Clock } from 'lucide-react'
import { DashboardLayout } from '@/components/layout/DashboardLayout'
import { JoinClassForm } from '@/components/classes/JoinClassForm'
import { AIActivityVisual } from '@/components/classes/AIActivityVisual'
import { Card } from '@/components/common/Card'
import { Badge } from '@/components/common/Badge'
import { Button } from '@/components/common/Button'
import { ConfirmDialog } from '@/components/common/ConfirmDialog'
import * as classService from '@/services/classService'
import type { LiveRecordingStatus } from '@/services/classService'
import type { ClassSession } from '@/types'

function describeLiveStatus(status: string): string {
  switch (status) {
    case 'loading_model':
      return 'Loading the local speech model…'
    case 'listening':
      return 'Listening for new speech'
    case 'processing':
      return 'Transcribing and classifying audio…'
    case 'lagging':
      return 'Live transcription is behind'
    case 'stopped':
      return 'Live transcription stopped'
    case 'unavailable':
    case 'error':
      return 'Live transcription unavailable'
    default:
      return 'Waiting for audio'
  }
}

export default function JoinClass() {
  const navigate = useNavigate()
  const [session, setSession] = useState<ClassSession | null>(null)
  const [lectureId, setLectureId] = useState<string | null>(null)
  const [hasAudio, setHasAudio] = useState(false)
  const [recordingStarted, setRecordingStarted] = useState(false)
  const [meetingLink, setMeetingLink] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isEnding, setIsEnding] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [liveStatus, setLiveStatus] = useState<LiveRecordingStatus | null>(null)
  const [livePollError, setLivePollError] = useState<string | null>(null)
  const [confirmEnd, setConfirmEnd] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current)
    }
  }, [])

  useEffect(() => {
    if (!session || !recordingStarted) {
      setLiveStatus(null)
      setLivePollError(null)
      return
    }

    let cancelled = false
    let timeout: ReturnType<typeof setTimeout> | null = null
    const pollLiveStatus = async () => {
      try {
        const status = await classService.getLiveRecordingStatus()
        if (!cancelled) {
          setLiveStatus(status)
          setLivePollError(null)
        }
      } catch (e) {
        if (!cancelled) {
          setLivePollError(
            e instanceof Error ? e.message : 'Could not refresh live transcription status.'
          )
        }
      } finally {
        if (!cancelled) timeout = setTimeout(pollLiveStatus, 2000)
      }
    }

    void pollLiveStatus()
    return () => {
      cancelled = true
      if (timeout) clearTimeout(timeout)
    }
  }, [session?.id, recordingStarted])

  // Creates the class and either uploads the recording or starts capturing the
  // meeting's audio. The backend hands back the lecture id the Processing page
  // polls (null until the class is ended when recording).
  const beginSession = async ({
    title,
    subject,
    meetingLink,
    file,
    recordingConsent,
  }: {
    title: string
    subject: string
    meetingLink: string
    file: File | null
    recordingConsent: boolean
  }): Promise<string | null> => {
    setIsSubmitting(true)
    setError(null)
    try {
      const started = await classService.startSession({
        title,
        subject,
        meetingLink,
        file,
        recordingConsent,
      })
      setSession(started.session)
      setLectureId(started.lectureId)
      setHasAudio(!!file)
      setRecordingStarted(started.recordingStarted)
      setMeetingLink(meetingLink.trim() || null)
      setElapsed(0)

      if (timerRef.current) clearInterval(timerRef.current)
      timerRef.current = setInterval(() => setElapsed((e) => e + 1), 1000)
      return null
    } catch (e) {
      const message =
        e instanceof classService.ApiError
          ? e.message
          : 'Could not start this class session. Is the backend running?'
      setError(message)
      return message
    } finally {
      setIsSubmitting(false)
    }
  }

  const handleJoin = ({
    title,
    subject,
    meetingLink,
    file,
    recordingConsent,
  }: {
    title: string
    subject: string
    meetingLink: string
    file: File | null
    recordingConsent: boolean
  }) => {
    void beginSession({ title, subject, meetingLink, file, recordingConsent })
  }

  // Fired by the form once the assistant bot has actually been admitted: the
  // class is created and system-audio recording starts, so ending the session
  // produces the notes, summary and class history.
  const handleStartBotSession = ({
    title,
    subject,
    meetingLink,
    recordingConsent,
  }: {
    title: string
    subject: string
    meetingLink: string
    recordingConsent: boolean
  }) => beginSession({ title, subject, meetingLink, file: null, recordingConsent })

  const handleEndClass = async () => {
    if (timerRef.current) clearInterval(timerRef.current)
    if (!session) return

    setIsEnding(true)
    setError(null)
    try {
      // Make the assistant leave the meeting first.
      if (meetingLink) {
        try {
          await classService.stopMeetingBot(meetingLink)
        } catch {
          // The bot may already be gone — that must not block generating notes.
        }
      }

      // When no file was uploaded, the lecture is built from the audio the
      // assistant recorded while the class was running.
      let finalLectureId = lectureId
      if (!finalLectureId && recordingStarted) {
        const stopped = await classService.stopMeetingRecording()
        finalLectureId = stopped.lectureId
      }

      if (!finalLectureId) {
        setError(
          'No recording was captured for this class, so there is nothing to process. ' +
            'Start a session and upload an audio file/transcript or join with the assistant bot.'
        )
        setIsEnding(false)
        return
      }

      navigate(`/processing/${session.id}`, { state: { session, lectureId: finalLectureId } })
    } catch (e) {
      setError(
        e instanceof classService.ApiError
          ? e.message
          : 'Could not finish this class session. Please try again.'
      )
      setIsEnding(false)
    }
  }

  const mins = String(Math.floor(elapsed / 60)).padStart(2, '0')
  const secs = String(elapsed % 60).padStart(2, '0')

  return (
    <DashboardLayout title="Join Class">
      {!session ? (
        <div className="py-6">
          <div className="mx-auto mb-8 max-w-xl text-center">
            <h2 className="text-2xl font-semibold text-white">Start a New Class Session</h2>
            <p className="mt-2 text-sm text-muted">
              Upload the lecture recording or transcript, and the AI pipeline will process it for you.
            </p>
          </div>
          {error && (
            <div className="mx-auto mb-5 max-w-xl rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">
              {error}
            </div>
          )}
          <JoinClassForm
            onJoin={handleJoin}
            onStartBotSession={handleStartBotSession}
            isSubmitting={isSubmitting}
          />
        </div>
      ) : (
        <div className="mx-auto max-w-2xl py-6">
          <Card strong className="text-center">
            <div className="mb-5 flex items-center justify-center gap-2">
              <Badge tone="cyan">
                <Radio className="h-3 w-3 animate-pulse" />
                Session Active
              </Badge>
            </div>

            <h2 className="text-xl font-semibold text-white">{session.title}</h2>
            <p className="mt-1 text-sm text-muted">{session.subject}</p>

            <div className="mt-8 flex justify-center">
              <AIActivityVisual size="lg" active />
            </div>

            <p className="mt-6 font-mono text-sm text-cyan">
              {hasAudio
                ? 'Recording ready — AI will process it when you end the session.'
                : recordingStarted
                  ? 'Live transcription and classification are running — final notes are processed when you end the session.'
                  : 'No recording attached — the assistant can keep the session open while you capture the meeting.'}
            </p>

            <div className="mx-auto mt-6 grid max-w-sm grid-cols-2 gap-3 text-left">
              <div className="rounded-xl border border-card-border bg-card/50 px-3.5 py-2.5">
                <p className="flex items-center gap-1.5 text-xs text-muted">
                  <Clock className="h-3.5 w-3.5" /> Elapsed
                </p>
                <p className="mt-1 font-mono text-sm text-white">
                  {mins}:{secs}
                </p>
              </div>
              <div className="rounded-xl border border-card-border bg-card/50 px-3.5 py-2.5">
                <p className="flex items-center gap-1.5 text-xs text-muted">
                  {hasAudio ? <FileAudio className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                  Audio Source
                </p>
                <p className="mt-1 text-sm text-white">
                  {hasAudio ? 'Uploaded file' : recordingStarted ? 'Assistant recording' : 'None'}
                </p>
              </div>
            </div>

            {recordingStarted && (
              <section
                className="mt-7 border-t border-card-border pt-5 text-left"
                aria-live="polite"
                aria-label="Live transcription and classification"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-white">
                    Live transcript and classification
                  </h3>
                  <Badge
                    tone={
                      liveStatus?.status === 'error' || liveStatus?.status === 'unavailable'
                        ? 'red'
                        : liveStatus?.status === 'lagging'
                          ? 'amber'
                          : 'cyan'
                    }
                  >
                    {describeLiveStatus(liveStatus?.status ?? 'starting')}
                  </Badge>
                </div>

                <p className="mt-1 text-xs text-muted">
                  Processed {Math.floor((liveStatus?.processedSeconds ?? 0) / 60)}m{' '}
                  {Math.floor((liveStatus?.processedSeconds ?? 0) % 60)}s of local speaker audio.
                </p>

                {(liveStatus?.error || livePollError) && (
                  <p className="mt-3 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                    {liveStatus?.error ?? livePollError}
                  </p>
                )}
                {liveStatus?.warning && (
                  <p className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                    {liveStatus.warning}
                  </p>
                )}

                {liveStatus?.summary && (
                  <div className="mt-4 rounded-xl border border-card-border bg-card/50 p-3">
                    <p className="text-xs font-semibold uppercase tracking-wide text-cyan">
                      Rolling summary
                    </p>
                    <p className="mt-2 text-sm leading-relaxed text-white/85">
                      {liveStatus.summary}
                    </p>
                  </div>
                )}

                {liveStatus?.announcements.length ? (
                  <div className="mt-4">
                    <p className="text-xs font-semibold uppercase tracking-wide text-amber-300">
                      Announcements
                    </p>
                    <ul className="mt-2 space-y-2">
                      {liveStatus.announcements.map((announcement, index) => (
                        <li
                          key={`${announcement.sourceSeconds}-${index}`}
                          className="rounded-lg border border-amber-400/30 bg-amber-400/10 px-3 py-2"
                        >
                          <Badge tone="amber">{announcement.category}</Badge>
                          <p className="mt-1.5 text-sm text-white/90">{announcement.text}</p>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}

                <div className="mt-4">
                  <p className="text-xs font-semibold uppercase tracking-wide text-muted">
                    Recent transcript
                  </p>
                  {liveStatus?.transcript.length ? (
                    <ul className="mt-2 max-h-60 space-y-2 overflow-y-auto pr-1">
                      {liveStatus.transcript.slice(-12).map((segment) => (
                        <li
                          key={segment.index}
                          className="flex items-start gap-2 rounded-lg border border-card-border bg-card/40 px-3 py-2"
                        >
                          <Badge tone="violet">{segment.category}</Badge>
                          <p className="text-left text-sm text-white/85">{segment.text}</p>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-sm text-muted">
                      Live results will appear after the local speech model finishes loading and
                      the first audio window is transcribed.
                    </p>
                  )}
                </div>
              </section>
            )}

            <Button
              variant="danger"
              size="lg"
              className="mt-8"
              isLoading={isEnding}
              disabled={isEnding}
              onClick={() => setConfirmEnd(true)}
            >
              <Square className="h-4 w-4" />
              End Class
            </Button>
          </Card>
        </div>
      )}

      <ConfirmDialog
        open={confirmEnd}
        title="End this class session?"
        description="The full recording will be processed into final notes, questions, and announcements. This cannot be undone."
        confirmLabel="End Class"
        destructive
        onConfirm={() => {
          setConfirmEnd(false)
          handleEndClass()
        }}
        onCancel={() => setConfirmEnd(false)}
      />
    </DashboardLayout>
  )
}
