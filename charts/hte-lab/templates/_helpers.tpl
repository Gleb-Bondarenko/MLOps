{{/*
Names and labels shared by every template. With the release named hte-lab
the objects keep the names of the plain manifests in k8s/: hte-lab-serve,
hte-lab-config, hte-lab-quota, hte-lab-limits.
*/}}

{{- define "hte-lab.serve" -}}
{{ .Release.Name }}-serve
{{- end }}

{{/* The pods' label the Service and the Deployment select by. A Deployment's
selector cannot change after creation, so it stays this one label. */}}
{{- define "hte-lab.selector" -}}
app: {{ include "hte-lab.serve" . }}
{{- end }}

{{- define "hte-lab.labels" -}}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ include "hte-lab.tag" . | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/part-of: hte-lab
{{- end }}

{{- define "hte-lab.tag" -}}
{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end }}
