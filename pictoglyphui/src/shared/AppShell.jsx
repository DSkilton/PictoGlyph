import React from 'react';

export default function AppShell({title, workspaceSwitch, actions, children}) {
    return <>
        <header className="app-header">
            <div className="app-brand"><h1>Picto<span className="brand-accent">Glyph</span></h1><span className="workspace-title">{title}</span></div>
            {workspaceSwitch}
            {actions && <div className="app-actions">{actions}</div>}
        </header>
        <main>{children}</main>
    </>;
}
