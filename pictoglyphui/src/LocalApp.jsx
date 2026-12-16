import React, {useState} from 'react';
import ResearchApp from './App.jsx';
import AcademicApp from '../collaboration/src/App.jsx';

export default function LocalApp() {
    const [workspace, setWorkspace] = useState('research');
    const workspaceSwitch = <nav className="workspace-switch" aria-label="Local workspaces">
        <button type="button" aria-pressed={workspace === 'research'} onClick={() => setWorkspace('research')}>Research</button>
        <button type="button" aria-pressed={workspace === 'academic'} onClick={() => setWorkspace('academic')}>Academic</button>
    </nav>;
    return workspace === 'research' ? <ResearchApp workspaceSwitch={workspaceSwitch} /> : <AcademicApp workspaceSwitch={workspaceSwitch} />;
}
