import React from 'react';
import AppShell from './shared/AppShell.jsx';

const reviewUrl = 'http://127.0.0.1:8765/';

export default function SignReview({workspaceSwitch}) {
    return <AppShell title="Sign review" workspaceSwitch={workspaceSwitch}>
        <div className="intro"><p>Review sign boundaries and metadata using the existing local review queue.</p><a href={reviewUrl} target="_blank" rel="noreferrer">Open reviewer directly ↗</a></div>
        <p className="muted">Requires the Python sign-review service on port 8765. Save your review before switching workspaces.</p>
        <iframe className="sign-review-frame" src={reviewUrl} title="Local sign review workspace" sandbox="allow-scripts allow-same-origin allow-downloads allow-modals" referrerPolicy="no-referrer" />
    </AppShell>;
}
