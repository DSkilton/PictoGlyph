import React from 'react';
import AppShell from './shared/AppShell.jsx';

const reviewUrl = 'http://127.0.0.1:8765/';

export default function SignReview({workspaceSwitch, preview = false}) {
    return <AppShell title="Sign review" workspaceSwitch={workspaceSwitch}>
        <div className="intro"><p>Review sign boundaries and metadata using the existing review interface.</p>{!preview && <a href={reviewUrl} target="_blank" rel="noreferrer">Open reviewer directly ↗</a>}</div>
        {preview ? <p className="portal-notice" role="status"><strong>Development preview:</strong> synthetic geometry exercises. No Python service or database is required. Practice decisions are held in memory and reset when you leave.</p> : <p className="muted">Real review requires the Python sign-review service on port 8765 and an existing review pack. Save before switching workspaces.</p>}
        <iframe className="sign-review-frame" src={preview ? '/__preview/sign-review' : reviewUrl} title="Local sign review workspace" sandbox={preview ? 'allow-scripts allow-modals' : 'allow-scripts allow-same-origin allow-downloads allow-modals'} referrerPolicy="no-referrer" />
    </AppShell>;
}
