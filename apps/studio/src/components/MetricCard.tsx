
interface Props {
      label: string
      value: string | number
      description?: string
      positive?: boolean
    }
    
    export default function MetricCard({
      label,
      value,
      description,
      positive = false,
    }: Props) {
    
      return (
        <div className="panel p-4 min-w-0">
    
          <div className="text-xs muted">
            {label}
          </div>
    
          <div
            className={`metric-value text-2xl mt-2 ${
              positive ? "text-green-600" : ""
            }`}
          >
            {value}
          </div>
    
          {description && (
            <div className="text-[11px] muted mt-1">
              {description}
            </div>
          )}
    
        </div>
      )
    }
    