import React, {createContext, useContext, useEffect, useState} from 'react';

const Session = createContext(null);

export function DraftSession({children}) {
    const [entries] = useState(() => new Map());
    useEffect(() => {
        function warn(event) {
            if (!entries.size) return;
            event.preventDefault();
            event.returnValue = true;
        }
        window.addEventListener('beforeunload',warn);
        return () => window.removeEventListener('beforeunload',warn);
    }, [entries]);
    return <Session.Provider value={entries}>{children}</Session.Provider>;
}

export function useDraft(key, initial) {
    const entries = useContext(Session);
    const [value,setValue] = useState(() => entries.get(key) ?? initial);
    function update(changes) {
        const next = {...value,...changes};
        entries.set(key,next);
        setValue(next);
    }
    function clear() {
        entries.delete(key);
        setValue(initial);
    }
    return {value,update,clear,dirty:entries.has(key)};
}
