# Supprime tout ce que le TP a cree (le cluster reste).
kubectl delete -f k8s/ --ignore-not-found
kubectl delete pod -l app=bc-load --ignore-not-found
