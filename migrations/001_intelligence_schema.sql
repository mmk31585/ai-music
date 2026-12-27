-- MUSE Context-Aware Music Intelligence Schema
-- Isolated from Go backend's `public` schema.
-- Python service NEVER mutates tables inside `public`.

CREATE SCHEMA IF NOT EXISTS intelligence;

CREATE TABLE IF NOT EXISTS intelligence.model_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(120) NOT NULL,
    version VARCHAR(64) NOT NULL,
    kind VARCHAR(40) NOT NULL, -- intent_parser | ranker | embedder | audio_analyzer
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS intelligence.track_features (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    track_id UUID NOT NULL,
    feature_version VARCHAR(64) NOT NULL DEFAULT 'v1',
    genre_tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    mood_tags JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{"tag":"nostalgic","confidence":0.91}]
    energy DOUBLE PRECISION,
    valence DOUBLE PRECISION,
    danceability DOUBLE PRECISION,
    acousticness DOUBLE PRECISION,
    instrumentalness DOUBLE PRECISION,
    tempo DOUBLE PRECISION,
    loudness DOUBLE PRECISION,
    language VARCHAR(16),
    duration INTEGER,
    analyzed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (track_id, feature_version)
);

CREATE INDEX IF NOT EXISTS idx_intelligence_track_features_track_id
    ON intelligence.track_features (track_id);

-- Optional pgvector embedding table (enable extension first if supported)
-- CREATE EXTENSION IF NOT EXISTS vector;
-- CREATE TABLE IF NOT EXISTS intelligence.track_embeddings (
--     id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
--     track_id UUID NOT NULL,
--     embedding_type VARCHAR(64) NOT NULL DEFAULT 'semantic_metadata',
--     model_name VARCHAR(120) NOT NULL,
--     model_version VARCHAR(64) NOT NULL,
--     embedding vector(384) NOT NULL,
--     created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
--     UNIQUE (track_id, embedding_type, model_version)
-- );

CREATE TABLE IF NOT EXISTS intelligence.user_taste_profiles (
    user_id UUID PRIMARY KEY,
    profile_version INTEGER NOT NULL DEFAULT 1,
    preferred_genres JSONB NOT NULL DEFAULT '{}'::jsonb,
    preferred_artists JSONB NOT NULL DEFAULT '{}'::jsonb,
    preferred_moods JSONB NOT NULL DEFAULT '{}'::jsonb,
    audio_preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    discovery_preference DOUBLE PRECISION NOT NULL DEFAULT 0.4,
    familiarity_preference DOUBLE PRECISION NOT NULL DEFAULT 0.6,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS intelligence.user_context_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    intent VARCHAR(64) NOT NULL DEFAULT 'contextual_discovery',
    mood JSONB NOT NULL DEFAULT '[]'::jsonb,
    activity VARCHAR(64),
    target_energy_min DOUBLE PRECISION,
    target_energy_max DOUBLE PRECISION,
    target_valence_min DOUBLE PRECISION,
    target_valence_max DOUBLE PRECISION,
    discovery_level DOUBLE PRECISION NOT NULL DEFAULT 0.4,
    familiarity DOUBLE PRECISION NOT NULL DEFAULT 0.6,
    constraints JSONB NOT NULL DEFAULT '{}'::jsonb,
    source VARCHAR(32) NOT NULL DEFAULT 'natural_language',
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_intelligence_context_user_expires
    ON intelligence.user_context_sessions (user_id, expires_at DESC);

CREATE TABLE IF NOT EXISTS intelligence.listening_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id VARCHAR(128) NOT NULL UNIQUE,
    user_id UUID NOT NULL,
    track_id UUID,
    session_id VARCHAR(128),
    recommendation_id UUID,
    context_id UUID,
    event_type VARCHAR(64) NOT NULL,
    position_seconds INTEGER,
    duration_seconds INTEGER,
    source VARCHAR(64),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_intelligence_events_user_time
    ON intelligence.listening_events (user_id, occurred_at DESC);

CREATE TABLE IF NOT EXISTS intelligence.recommendation_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    context_id UUID,
    session_id VARCHAR(128),
    strategy VARCHAR(64) NOT NULL DEFAULT 'context_aware',
    model_version VARCHAR(64) NOT NULL DEFAULT 'ranker-v1',
    request_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS intelligence.recommendation_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    recommendation_id UUID NOT NULL REFERENCES intelligence.recommendation_requests(id) ON DELETE CASCADE,
    track_id UUID NOT NULL,
    rank INTEGER NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    taste_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    context_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    novelty_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    diversity_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    category VARCHAR(32) NOT NULL DEFAULT 'familiar', -- familiar | discovery | unexpected
    explanation_code VARCHAR(64) NOT NULL DEFAULT 'CONTEXT_AND_TASTE_MATCH'
);

CREATE INDEX IF NOT EXISTS idx_intelligence_rec_items_rec_id
    ON intelligence.recommendation_items (recommendation_id);

CREATE TABLE IF NOT EXISTS intelligence.recommendation_feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    recommendation_id UUID,
    track_id UUID,
    feedback_type VARCHAR(64) NOT NULL,
    feedback_value JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_intelligence_feedback_user_time
    ON intelligence.recommendation_feedback (user_id, created_at DESC);
