import { For, Show, createMemo, createSignal, onMount } from 'solid-js';
import {
  exportLabeledSamples,
  fetchCachedVideos,
  getSectionSliceUrl,
  loadCachedVideo,
  mergeCharacters,
  processYouTubeUrl,
  reclusterVideo,
  uploadAudioFile,
} from './api';
import type {
  CachedVideoSummary,
  ExportResponse,
  ProcessVideoResponse,
  SectionLabelDraft,
} from './types';

export default function App() {
  const [inputMode, setInputMode] = createSignal<'youtube' | 'local'>('youtube');
  const [urlInput, setUrlInput] = createSignal('');
  const [selectedFile, setSelectedFile] = createSignal<File | null>(null);
  const [isDragging, setIsDragging] = createSignal(false);
  const [forceRescan, setForceRescan] = createSignal(false);
  const [isProcessing, setIsProcessing] = createSignal(false);
  const [isRegrouping, setIsRegrouping] = createSignal(false);
  const [progressMsg, setProgressMsg] = createSignal('');
  const [isExporting, setIsExporting] = createSignal(false);
  const [errorMsg, setErrorMsg] = createSignal<string | null>(null);

  const [cacheDir, setCacheDir] = createSignal('');
  const [cachedVideos, setCachedVideos] = createSignal<CachedVideoSummary[]>([]);
  const [activeVideo, setActiveVideo] = createSignal<ProcessVideoResponse | null>(null);
  const [exportResult, setExportResult] = createSignal<ExportResponse | null>(null);

  const [similarityThreshold, setSimilarityThreshold] = createSignal(0.48);
  const [audioSource, setAudioSource] = createSignal<'vocals' | 'original'>('vocals');
  const [mergeTargets, setMergeTargets] = createSignal<Record<number, number>>({});

  const [selectedClusterFilter, setSelectedClusterFilter] = createSignal<number | 'all'>('all');
  const [clusterNames, setClusterNames] = createSignal<Record<number, string>>({});
  const [sectionDrafts, setSectionDrafts] = createSignal<Record<string, SectionLabelDraft>>({});

  async function refreshCache() {
    try {
      const data = await fetchCachedVideos();
      setCacheDir(data.cache_dir);
      setCachedVideos(data.videos);
    } catch {
      // Backend may not be running yet during initial page load
    }
  }

  onMount(() => {
    void refreshCache();
  });

  function initDraftsForVideo(data: ProcessVideoResponse, preserveClusterNames = false) {
    setActiveVideo(data);
    setExportResult(null);
    setSelectedClusterFilter('all');
    if (!preserveClusterNames) {
      setClusterNames({});
    }
    if (typeof data.scan.similarity_threshold === 'number') {
      setSimilarityThreshold(data.scan.similarity_threshold);
    }
    setAudioSource(data.scan.has_vocals ? 'vocals' : 'original');

    const defaultMerge: Record<number, number> = {};
    for (const char of data.scan.characters) {
      const other = data.scan.characters.find((c) => c.cluster_id !== char.cluster_id);
      if (other) {
        defaultMerge[char.cluster_id] = other.cluster_id;
      }
    }
    setMergeTargets(defaultMerge);

    const initial: Record<string, SectionLabelDraft> = {};
    for (const sec of data.scan.sections) {
      initial[sec.section_id] = {
        selected: false,
        character_name: '',
        segment_name: '',
        trim_start: sec.start,
        trim_end: sec.end,
      };
    }
    setSectionDrafts(initial);
  }

  async function handleProcessSubmit(e: Event) {
    e.preventDefault();
    const url = urlInput().trim();
    if (!url) return;

    setErrorMsg(null);
    setIsProcessing(true);
    setProgressMsg('Starting download & scan...');
    try {
      const result = await processYouTubeUrl(url, forceRescan(), (msg) => setProgressMsg(msg));
      initDraftsForVideo(result);
      await refreshCache();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to process YouTube URL');
    } finally {
      setIsProcessing(false);
      setProgressMsg('');
    }
  }

  function formatFileSize(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function handleUploadSubmit(e: Event) {
    e.preventDefault();
    const file = selectedFile();
    if (!file) return;

    setErrorMsg(null);
    setIsProcessing(true);
    setProgressMsg(`Uploading ${file.name}...`);
    try {
      const result = await uploadAudioFile(file, forceRescan(), (msg) => setProgressMsg(msg));
      initDraftsForVideo(result);
      await refreshCache();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to upload audio file');
    } finally {
      setIsProcessing(false);
      setProgressMsg('');
    }
  }

  async function handleLoadCached(videoId: string) {
    setErrorMsg(null);
    setIsProcessing(true);
    setProgressMsg(`Loading cached source ${videoId}...`);
    try {
      const result = await loadCachedVideo(videoId);
      if (result.metadata.webpage_url) {
        setUrlInput(result.metadata.webpage_url);
      } else {
        setUrlInput('');
      }
      initDraftsForVideo(result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load cached video');
    } finally {
      setIsProcessing(false);
      setProgressMsg('');
    }
  }

  const presetValues = createMemo(() => {
    const presets = activeVideo()?.scan.similarity_presets;
    if (presets) return presets;
    const backend = activeVideo()?.scan.embedding_backend;
    if (backend === 'dsp') {
      return { loose: 0.75, balanced: 0.85, strict: 0.92 };
    }
    if (backend === 'wavlm') {
      return { loose: 0.78, balanced: 0.83, strict: 0.88 };
    }
    return { loose: 0.40, balanced: 0.48, strict: 0.56 };
  });

  const sliderBounds = createMemo(() => ({
    min: activeVideo()?.scan.slider_min ?? 0.25,
    max: activeVideo()?.scan.slider_max ?? 0.75,
  }));

  async function handleRecluster(thresholdOverride?: number) {
    const video = activeVideo();
    if (!video) return;
    const nextThreshold = thresholdOverride ?? similarityThreshold();
    setSimilarityThreshold(nextThreshold);
    setErrorMsg(null);
    setIsRegrouping(true);
    try {
      const updated = await reclusterVideo(video.metadata.video_id, nextThreshold);
      initDraftsForVideo(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to re-group characters');
    } finally {
      setIsRegrouping(false);
    }
  }

  async function handleMergeCluster(sourceId: number) {
    const video = activeVideo();
    const targetId = mergeTargets()[sourceId];
    if (!video || !targetId || sourceId === targetId) return;
    setErrorMsg(null);
    setIsRegrouping(true);
    try {
      const updated = await mergeCharacters(video.metadata.video_id, sourceId, targetId);
      initDraftsForVideo(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to merge characters');
    } finally {
      setIsRegrouping(false);
    }
  }

  function updateClusterName(clusterId: number, name: string) {
    setClusterNames((prev) => ({ ...prev, [clusterId]: name }));
    const video = activeVideo();
    if (!video) return;
    setSectionDrafts((prev) => {
      const next = { ...prev };
      for (const sec of video.scan.sections) {
        if (sec.cluster_id === clusterId) {
          const existing = next[sec.section_id];
          if (existing) {
            next[sec.section_id] = {
              ...existing,
              character_name: name,
            };
          }
        }
      }
      return next;
    });
  }

  function toggleSectionSelected(sectionId: string, clusterId: number, checked: boolean) {
    setSectionDrafts((prev) => {
      const existing = prev[sectionId];
      if (!existing) return prev;
      const defaultChar = clusterNames()[clusterId] || existing.character_name;
      return {
        ...prev,
        [sectionId]: {
          ...existing,
          selected: checked,
          character_name: defaultChar,
        },
      };
    });
  }

  function updateSectionDraft<K extends keyof SectionLabelDraft>(
    sectionId: string,
    field: K,
    value: SectionLabelDraft[K],
  ) {
    setSectionDrafts((prev) => {
      const existing = prev[sectionId];
      if (!existing) return prev;
      return {
        ...prev,
        [sectionId]: {
          ...existing,
          [field]: value,
        },
      };
    });
  }

  const visibleSections = createMemo(() => {
    const video = activeVideo();
    if (!video) return [];
    const filter = selectedClusterFilter();
    if (filter === 'all') return video.scan.sections;
    return video.scan.sections.filter((sec) => sec.cluster_id === filter);
  });

  const selectedExports = createMemo(() => {
    const video = activeVideo();
    if (!video) return [];
    const drafts = sectionDrafts();
    return video.scan.sections
      .map((sec, idx) => {
        const draft = drafts[sec.section_id];
        if (!draft?.selected) return null;
        const charName = draft.character_name.trim() || sec.cluster_label;
        const segName =
          draft.segment_name.trim() || `segment_${String(idx + 1).padStart(3, '0')}`;
        const start = Math.max(sec.start, Math.min(draft.trim_start, sec.end));
        const end = Math.min(sec.end, Math.max(draft.trim_end, start + 0.1));
        return {
          section_id: sec.section_id,
          start: Number(start.toFixed(2)),
          end: Number(end.toFixed(2)),
          character_name: charName,
          segment_name: segName,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
  });

  async function handleCompleteExport() {
    const video = activeVideo();
    const selections = selectedExports();
    if (!video || selections.length === 0) return;

    setErrorMsg(null);
    setIsExporting(true);
    try {
      const res = await exportLabeledSamples(video.metadata.video_id, selections);
      setExportResult(res);
      await refreshCache();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to extract and clean samples');
    } finally {
      setIsExporting(false);
    }
  }

  const effectiveSliceSource = createMemo<'vocals' | 'original' | undefined>(() => {
    const video = activeVideo();
    if (!video?.scan.has_vocals) return undefined;
    return audioSource();
  });

  return (
    <div class="app-shell">
      <header class="header">
        <div>
          <h1>Character Audio Sample Extractor</h1>
          <p>
            Provide a YouTube URL or upload a local recording (FLAC, WAV, and more), isolate vocals
            from music, group clean spoken lines by voiceprint, and export trimmed WAV clips.
          </p>
        </div>
        <Show when={cacheDir()}>
          <span class="badge">Cache: {cacheDir()}</span>
        </Show>
      </header>

      <section class="card">
        <h2 class="card-title">1. Audio Input (YouTube or Local File)</h2>
        <div class="filter-tabs" style={{ 'margin-bottom': '12px' }}>
          <button
            type="button"
            class="filter-tab"
            classList={{ active: inputMode() === 'youtube' }}
            onClick={() => setInputMode('youtube')}
            disabled={isProcessing()}
          >
            YouTube URL
          </button>
          <button
            type="button"
            class="filter-tab"
            classList={{ active: inputMode() === 'local' }}
            onClick={() => setInputMode('local')}
            disabled={isProcessing()}
          >
            Local Audio File
          </button>
        </div>

        <Show
          when={inputMode() === 'youtube'}
          fallback={
            <form class="upload-row" onSubmit={handleUploadSubmit}>
              <label
                class="upload-dropzone"
                classList={{ dragging: isDragging(), disabled: isProcessing() }}
                onDragOver={(e) => {
                  e.preventDefault();
                  if (!isProcessing()) setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  if (isProcessing()) return;
                  const file = e.dataTransfer?.files?.[0];
                  if (file) setSelectedFile(file);
                }}
              >
                <input
                  class="upload-file-input"
                  type="file"
                  accept=".flac,.wav,.mp3,.m4a,.ogg,.opus,.aac,.webm,.aiff,.aif,.wma,audio/*"
                  disabled={isProcessing()}
                  onChange={(e) => {
                    const file = e.currentTarget.files?.[0] ?? null;
                    setSelectedFile(file);
                  }}
                />
                <Show
                  when={selectedFile()}
                  fallback={
                    <>
                      <strong>Choose a recording or drag &amp; drop here</strong>
                      <span class="muted">
                        FLAC, WAV, MP3, M4A, OGG, Opus, AAC, WebM, AIFF, WMA
                      </span>
                    </>
                  }
                >
                  {(file) => (
                    <>
                      <strong>{file().name}</strong>
                      <span class="muted">{formatFileSize(file().size)} · click to change</span>
                    </>
                  )}
                </Show>
              </label>
              <div class="upload-actions">
                <label class="badge" style={{ cursor: 'pointer', gap: '6px' }}>
                  <input
                    type="checkbox"
                    checked={forceRescan()}
                    onChange={(e) => setForceRescan(e.currentTarget.checked)}
                    disabled={isProcessing()}
                  />
                  Force rescan
                </label>
                <button
                  class="btn btn-primary"
                  type="submit"
                  disabled={isProcessing() || !selectedFile()}
                >
                  {isProcessing() ? 'Processing...' : 'Upload & Scan'}
                </button>
              </div>
            </form>
          }
        >
          <form class="input-row" onSubmit={handleProcessSubmit}>
            <input
              class="input input-url"
              type="text"
              placeholder="Paste YouTube URL or 11-char Video ID (e.g. https://www.youtube.com/watch?v=...)"
              value={urlInput()}
              onInput={(e) => setUrlInput(e.currentTarget.value)}
              disabled={isProcessing()}
            />
            <label class="badge" style={{ cursor: 'pointer', gap: '6px' }}>
              <input
                type="checkbox"
                checked={forceRescan()}
                onChange={(e) => setForceRescan(e.currentTarget.checked)}
                disabled={isProcessing()}
              />
              Force rescan
            </label>
            <button
              class="btn btn-primary"
              type="submit"
              disabled={isProcessing() || !urlInput().trim()}
            >
              {isProcessing() ? 'Processing...' : 'Download & Scan'}
            </button>
          </form>
        </Show>

        <Show when={isProcessing() && progressMsg()}>
          <div class="muted" style={{ 'margin-top': '10px' }}>
            Status: <strong>{progressMsg()}</strong>
          </div>
        </Show>

        <Show when={cachedVideos().length > 0}>
          <div style={{ 'margin-top': '14px' }}>
            <div class="muted">Cached sources (click to reopen):</div>
            <div class="cache-chips">
              <For each={cachedVideos()}>
                {(vid) => (
                  <button
                    type="button"
                    class="cache-chip"
                    onClick={() => handleLoadCached(vid.video_id)}
                    disabled={isProcessing()}
                  >
                    <span
                      class="source-tag"
                      classList={{ local: vid.source_type === 'local' }}
                    >
                      {vid.source_type === 'local' ? 'Local' : 'YT'}
                    </span>
                    <strong>{vid.video_id}</strong> · {vid.title}
                  </button>
                )}
              </For>
            </div>
          </div>
        </Show>
      </section>

      <Show when={errorMsg()}>
        <div class="error-banner">{errorMsg()}</div>
      </Show>

      <Show when={activeVideo()}>
        {(video) => (
          <>
            <section class="card">
              <div class="card-title">
                <span>2. Detected Characters (Voice Clusters)</span>
                <div style={{ display: 'flex', gap: '8px', 'flex-wrap': 'wrap' }}>
                  <span class="badge badge-accent">ID: {video().metadata.video_id}</span>
                  <span class="badge">{video().metadata.duration}s</span>
                  <Show when={video().scan.has_vocals}>
                    <span class="badge badge-success">Vocals isolated (Demucs)</span>
                  </Show>
                  <Show when={video().scan.embedding_backend === 'wespeaker'}>
                    <span class="badge badge-accent">WeSpeaker voiceprints</span>
                  </Show>
                  <Show when={video().scan.embedding_backend === 'wavlm'}>
                    <span class="badge badge-accent">WavLM voiceprints</span>
                  </Show>
                  <Show when={video().scan.embedding_backend === 'dsp'}>
                    <span class="badge">DSP fallback</span>
                  </Show>
                </div>
              </div>
              <p class="muted" style={{ margin: '0 0 12px' }}>
                Listen to each detected character&apos;s sample and name the character. Adjust voice
                grouping sensitivity below to instantly re-group without re-running vocal separation,
                or merge any split clusters directly.
              </p>

              <div class="sensitivity-bar">
                <span class="muted" style={{ 'font-weight': 600 }}>
                  Voice Grouping Sensitivity: <strong>{similarityThreshold().toFixed(2)}</strong>
                </span>
                <div class="preset-group">
                  <button
                    type="button"
                    class="preset-btn"
                    classList={{
                      active: Math.abs(similarityThreshold() - presetValues().loose) < 0.005,
                    }}
                    disabled={isRegrouping()}
                    onClick={() => handleRecluster(presetValues().loose)}
                  >
                    Loose
                  </button>
                  <button
                    type="button"
                    class="preset-btn"
                    classList={{
                      active: Math.abs(similarityThreshold() - presetValues().balanced) < 0.005,
                    }}
                    disabled={isRegrouping()}
                    onClick={() => handleRecluster(presetValues().balanced)}
                  >
                    Balanced
                  </button>
                  <button
                    type="button"
                    class="preset-btn"
                    classList={{
                      active: Math.abs(similarityThreshold() - presetValues().strict) < 0.005,
                    }}
                    disabled={isRegrouping()}
                    onClick={() => handleRecluster(presetValues().strict)}
                  >
                    Strict
                  </button>
                </div>
                <input
                  class="sensitivity-slider"
                  type="range"
                  min={sliderBounds().min}
                  max={sliderBounds().max}
                  step="0.01"
                  value={similarityThreshold()}
                  disabled={isRegrouping()}
                  onInput={(e) => setSimilarityThreshold(parseFloat(e.currentTarget.value))}
                />
                <button
                  type="button"
                  class="btn btn-secondary btn-sm"
                  disabled={isRegrouping()}
                  onClick={() => handleRecluster()}
                >
                  {isRegrouping() ? 'Re-grouping...' : 'Re-group'}
                </button>
              </div>

              <div class="character-grid">
                <For each={video().scan.characters}>
                  {(char) => (
                    <div class="character-card">
                      <div
                        style={{
                          display: 'flex',
                          'justify-content': 'space-between',
                          'align-items': 'center',
                        }}
                      >
                        <strong>
                          {clusterNames()[char.cluster_id]?.trim() || char.default_label}
                        </strong>
                        <span class="badge">
                          {char.segment_count} segments · {char.sample_duration}s sample
                        </span>
                      </div>
                      <audio
                        controls
                        preload="none"
                        src={`${char.sample_url}?v=${encodeURIComponent(video().scan.scanned_at)}`}
                      />
                      <div style={{ display: 'flex', gap: '8px' }}>
                        <input
                          class="input"
                          style={{ flex: 1 }}
                          type="text"
                          placeholder={`Name ${char.default_label} (e.g. Alice)`}
                          value={clusterNames()[char.cluster_id] || ''}
                          onInput={(e) => updateClusterName(char.cluster_id, e.currentTarget.value)}
                        />
                        <button
                          type="button"
                          class="btn btn-secondary"
                          onClick={() => setSelectedClusterFilter(char.cluster_id)}
                        >
                          Show Segments
                        </button>
                      </div>
                      <Show when={video().scan.characters.length > 1}>
                        <div class="merge-row">
                          <span class="muted">Merge into:</span>
                          <select
                            class="input"
                            value={mergeTargets()[char.cluster_id] ?? ''}
                            onChange={(e) => {
                              const val = parseInt(e.currentTarget.value, 10);
                              if (!Number.isNaN(val)) {
                                setMergeTargets((prev) => ({
                                  ...prev,
                                  [char.cluster_id]: val,
                                }));
                              }
                            }}
                            disabled={isRegrouping()}
                          >
                            <For
                              each={video().scan.characters.filter(
                                (c) => c.cluster_id !== char.cluster_id,
                              )}
                            >
                              {(other) => (
                                <option value={other.cluster_id}>
                                  {clusterNames()[other.cluster_id]?.trim() || other.default_label}
                                </option>
                              )}
                            </For>
                          </select>
                          <button
                            type="button"
                            class="btn btn-secondary btn-sm"
                            disabled={isRegrouping()}
                            onClick={() => handleMergeCluster(char.cluster_id)}
                          >
                            Merge
                          </button>
                        </div>
                      </Show>
                    </div>
                  )}
                </For>
              </div>
            </section>

            <section class="card">
              <div class="card-title">
                <span>3. Select Speaking Segments &amp; Trim Start/Stop</span>
                <div style={{ display: 'flex', gap: '8px', 'align-items': 'center', 'flex-wrap': 'wrap' }}>
                  <Show when={video().scan.has_vocals}>
                    <div class="preset-group">
                      <button
                        type="button"
                        class="preset-btn"
                        classList={{ active: audioSource() === 'vocals' }}
                        onClick={() => setAudioSource('vocals')}
                      >
                        Play: Vocals
                      </button>
                      <button
                        type="button"
                        class="preset-btn"
                        classList={{ active: audioSource() === 'original' }}
                        onClick={() => setAudioSource('original')}
                      >
                        Original
                      </button>
                    </div>
                  </Show>
                  <span class="badge badge-success">
                    {selectedExports().length} selected to extract
                  </span>
                </div>
              </div>

              <div class="filter-tabs">
                <button
                  type="button"
                  class="filter-tab"
                  classList={{ active: selectedClusterFilter() === 'all' }}
                  onClick={() => setSelectedClusterFilter('all')}
                >
                  All Characters ({video().scan.sections.length})
                </button>
                <For each={video().scan.characters}>
                  {(char) => (
                    <button
                      type="button"
                      class="filter-tab"
                      classList={{ active: selectedClusterFilter() === char.cluster_id }}
                      onClick={() => setSelectedClusterFilter(char.cluster_id)}
                    >
                      {clusterNames()[char.cluster_id]?.trim() || char.default_label} (
                      {char.segment_count})
                    </button>
                  )}
                </For>
              </div>

              <div class="sections-list">
                <For each={visibleSections()}>
                  {(sec) => {
                    const draft = () =>
                      sectionDrafts()[sec.section_id] || {
                        selected: false,
                        character_name: '',
                        segment_name: '',
                        trim_start: sec.start,
                        trim_end: sec.end,
                      };

                    return (
                      <div class="section-row" classList={{ 'is-labeled': draft().selected }}>
                        <div class="section-main">
                          <label
                            class="badge"
                            style={{ cursor: 'pointer', gap: '6px', padding: '6px 10px' }}
                          >
                            <input
                              type="checkbox"
                              checked={draft().selected}
                              onChange={(e) =>
                                toggleSectionSelected(
                                  sec.section_id,
                                  sec.cluster_id,
                                  e.currentTarget.checked,
                                )
                              }
                            />
                            Extract
                          </label>

                          <div>
                            <div class="timecode">
                              {sec.start_tc} – {sec.end_tc}
                            </div>
                            <div class="muted">
                              {sec.duration}s ·{' '}
                              {clusterNames()[sec.cluster_id]?.trim() || sec.cluster_label}
                            </div>
                          </div>

                          <audio
                            controls
                            preload="none"
                            src={getSectionSliceUrl(
                              video().metadata.video_id,
                              sec.start,
                              sec.end,
                              effectiveSliceSource(),
                            )}
                          />
                        </div>

                        <Show when={draft().selected}>
                          <div class="section-controls">
                            <label class="field-label">
                              Character Name
                              <input
                                class="input"
                                type="text"
                                placeholder="e.g. Alice"
                                value={draft().character_name}
                                onInput={(e) =>
                                  updateSectionDraft(
                                    sec.section_id,
                                    'character_name',
                                    e.currentTarget.value,
                                  )
                                }
                              />
                            </label>

                            <label class="field-label">
                              Segment Name
                              <input
                                class="input"
                                type="text"
                                placeholder="e.g. intro_line"
                                value={draft().segment_name}
                                onInput={(e) =>
                                  updateSectionDraft(
                                    sec.section_id,
                                    'segment_name',
                                    e.currentTarget.value,
                                  )
                                }
                              />
                            </label>

                            <label class="field-label">
                              Start (s) [{sec.start}–{sec.end}]
                              <input
                                class="input"
                                type="number"
                                step="0.1"
                                min={sec.start}
                                max={draft().trim_end - 0.1}
                                value={draft().trim_start}
                                onInput={(e) => {
                                  const val = parseFloat(e.currentTarget.value);
                                  if (!Number.isNaN(val)) {
                                    updateSectionDraft(sec.section_id, 'trim_start', val);
                                  }
                                }}
                              />
                            </label>

                            <label class="field-label">
                              Stop (s) [{sec.start}–{sec.end}]
                              <input
                                class="input"
                                type="number"
                                step="0.1"
                                min={draft().trim_start + 0.1}
                                max={sec.end}
                                value={draft().trim_end}
                                onInput={(e) => {
                                  const val = parseFloat(e.currentTarget.value);
                                  if (!Number.isNaN(val)) {
                                    updateSectionDraft(sec.section_id, 'trim_end', val);
                                  }
                                }}
                              />
                            </label>

                            <label class="field-label">
                              Preview Trimmed Selection
                              <audio
                                controls
                                preload="none"
                                src={getSectionSliceUrl(
                                  video().metadata.video_id,
                                  Math.max(sec.start, draft().trim_start),
                                  Math.min(
                                    sec.end,
                                    Math.max(draft().trim_end, draft().trim_start + 0.1),
                                  ),
                                  effectiveSliceSource(),
                                )}
                              />
                            </label>
                          </div>
                        </Show>
                      </div>
                    );
                  }}
                </For>
              </div>

              <div class="footer-bar">
                <span class="muted">
                  Saved under{' '}
                  <code>
                    cache/{video().metadata.video_id}/&lt;character&gt;/&lt;segment&gt;.wav
                  </code>
                </span>
                <button
                  type="button"
                  class="btn btn-success"
                  disabled={isExporting() || selectedExports().length === 0}
                  onClick={handleCompleteExport}
                >
                  {isExporting()
                    ? 'Cleaning & Exporting WAVs...'
                    : `Complete & Export (${selectedExports().length})`}
                </button>
              </div>
            </section>
          </>
        )}
      </Show>

      <Show when={exportResult()}>
        {(res) => (
          <section class="card">
            <div class="card-title">
              <span>4. Exported Clean WAV Files</span>
              <span class="badge badge-success">{res().exported_count} saved</span>
            </div>
            <p class="muted" style={{ margin: '0 0 12px' }}>
              Saved inside <code>{res().cache_folder}</code>
            </p>
            <div class="export-list">
              <For each={res().files}>
                {(file) => (
                  <div class="export-item">
                    <div
                      style={{
                        display: 'flex',
                        'justify-content': 'space-between',
                        'align-items': 'center',
                      }}
                    >
                      <strong>
                        {file.character_name} / {file.filename}
                      </strong>
                      <span class="badge">{file.duration}s</span>
                    </div>
                    <div class="muted">{file.relative_path}</div>
                    <audio controls preload="none" src={file.url} />
                  </div>
                )}
              </For>
            </div>
          </section>
        )}
      </Show>
    </div>
  );
}
