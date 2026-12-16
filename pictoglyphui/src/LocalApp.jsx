import React, {useState} from 'react';
import ResearchApp from './App.jsx';
import AcademicApp from '../collaboration/src/App.jsx';
import SignReview from './SignReview.jsx';

export default function LocalApp() {
    const [workspace, setWorkspace] = useState('research');
    function select(next) {
        if (workspace === 'sign-review' && next !== workspace && !window.confirm('Leave sign review? Any unsaved changes may be lost.')) return;
        setWorkspace(next);
    }
    const workspaceSwitch = <nav className="workspace-switch" aria-label="Local workspaces">
        <button type="button" aria-pressed={workspace === 'research'} onClick={() => select('research')}>Research</button>
        <button type="button" aria-pressed={workspace === 'sign-review'} onClick={() => select('sign-review')}>Sign review</button>
        <button type="button" aria-pressed={workspace === 'academic'} onClick={() => select('academic')}>Academic</button>
    </nav>;
    if (workspace === 'sign-review') return <SignReview workspaceSwitch={workspaceSwitch} />;
    return workspace === 'research' ? <ResearchApp workspaceSwitch={workspaceSwitch} /> : <AcademicApp workspaceSwitch={workspaceSwitch} />;
}
