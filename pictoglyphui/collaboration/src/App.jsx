import React,{useEffect,useState} from 'react';
import AppShell from '../../src/shared/AppShell.jsx';
import {api} from './api.js';
import AuthScreen from './AuthScreen.jsx';
import Catalogue from './Catalogue.jsx';
import ContributionPages from './ContributionPages.jsx';
import Profile from './Profile.jsx';

export default function App({workspaceSwitch, previewClient}) {
    const client = previewClient || api;
    const preview = Boolean(previewClient);
    const [session,setSession]=useState(preview ? null : undefined),[page,setPage]=useState('catalogue'),[error,setError]=useState('');
    async function refresh(signal) {
        try{const next=await client.me(signal);if(!signal?.aborted){setSession(next);setError('');}}catch(e){if(signal?.aborted)return;if(e.status===401){setSession(null);setError('');}else{setSession(null);setError(e.message);}}
    }
    useEffect(()=>{if(preview)return;const controller=new AbortController();refresh(controller.signal);return()=>controller.abort();},[preview]);
    async function logout(){try{await client.logout();setError('');setPage('catalogue');setSession(null);}catch(e){if(e.status===401){setSession(null);}else setError(e.message);}}
    const reviewer=session?.roles.some(r=>['ROLE_REVIEWER','ROLE_ADMIN'].includes(r));
    const pages=[['catalogue','Catalogue'],['contributions','My contributions'],...(reviewer?[['review','Review queue']]:[]),['profile','Profile']];
    return <AppShell title="Academic collaboration" workspaceSwitch={workspaceSwitch} actions={session&&<nav className="portal-nav" aria-label="Academic workspace">{pages.map(([id,title])=><button key={id} aria-current={page===id?'page':undefined} onClick={()=>setPage(id)}>{title}</button>)}<button onClick={logout}>Sign out</button></nav>}>{preview&&<p className="portal-notice" role="status"><strong>Development preview:</strong> fictional data, no real account, no database connection. Changes are not saved.</p>}{error&&<p role="alert" className="error">{error}</p>}{session===undefined?<p role="status">Checking account…</p>:!session?(preview?<section className="portal-panel"><h2>Academic preview</h2><p>Open the academic pages as a demonstration reviewer, without credentials or a backend.</p><button className="portal-primary" onClick={async()=>{setPage('catalogue');await refresh();}}>Sign in to preview</button></section>:<AuthScreen signedIn={async()=>{setPage('catalogue');await refresh();}}/>):page==='contributions'?<ContributionPages key="mine" client={client}/>:page==='review'&&reviewer?<ContributionPages key="review" review client={client}/>:page==='profile'?<Profile session={session} refresh={refresh} client={client} preview={preview}/>:<Catalogue client={client} openContributions={()=>setPage('contributions')}/>}</AppShell>;
}
