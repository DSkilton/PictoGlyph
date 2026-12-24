import {useCallback, useEffect, useRef, useState} from 'react';
import {joinPage} from './collection.js';

export function useCollection(client, script='', missingField='', releaseId) {
    const [page, setPage] = useState(null);
    const [error, setError] = useState('');
    const [loading, setLoading] = useState(true);
    const current = useRef(null);

    const load = useCallback(async previous => {
        current.current?.abort();
        const controller = new AbortController();
        current.current = controller;
        const {signal} = controller;
        setLoading(true);
        setError('');
        try {
            const query = {releaseId:previous?.releaseId ?? releaseId, afterId:previous?.nextAfterId, script, missingField};
            const result = await client.catalogue(query,signal);
            if (!signal.aborted) setPage(joinPage(previous,result));
        } catch (e) {
            if (!signal.aborted) setError(e.message);
        } finally {
            if (!signal.aborted) setLoading(false);
        }
    },[client,script,missingField,releaseId]);

    useEffect(() => {
        setPage(null);
        if (releaseId !== null) load();
        return () => current.current?.abort();
    },[load,releaseId]);

    return {page,loading,error,retry:() => load(page?.nextAfterId ? page : null),more:() => load(page)};
}
